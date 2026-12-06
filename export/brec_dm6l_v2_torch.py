"""
Standalone PyTorch implementation of BReC-DM6L-v2-50M (zero MLX / brec dependency) with exact MLX parity.
Architecture:
  - 6-Layer Untied Dual-Memory Backbone (4x SWA-128 RoPE + 2x Global-NoPE SSMax-Sink with 1 shared global KV pair)
  - 16B Compositional Byte-Aware CharHead-16k with bounded char_alpha = 2 * sigmoid(char_alpha_logit)
  - FG2-GDN2-Neg (8x32): decoupled erase b_t in (0,2) + write w_t in (0,1), scalar decay, exact C=32 WY block-doubling
  - Dual-Depth Single-Table VectorizedEngram (after_global2 + after_global4, d_emb_head=24 each, bit-exact u32 hash)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_MASK32 = 0xFFFFFFFF


@dataclass
class BReCDM6LV2TorchConfig:
    name: str = "brec-dm6l-v2-50m"
    vocab_size: int = 16384
    max_token_bytes: int = 16
    d_char: int = 24
    char_hidden: int = 384
    id_rank: int = 384
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ffn: int = 3584
    swa_window: int = 128
    rope_theta: float = 10000.0
    fg2_heads: int = 8
    fg2_d_head: int = 32
    fg2_chunk_size: int = 32
    engram_d_emb_head: int = 24
    engram_bigram_sizes: Tuple[int, ...] = (16381, 16369, 16363, 16349)
    engram_trigram_sizes: Tuple[int, ...] = (32749, 32719, 32717, 32713)
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_json(cls, path: Path) -> "BReCDM6LV2TorchConfig":
        data = json.loads(Path(path).read_text())
        for k in ("engram_bigram_sizes", "engram_trigram_sizes"):
            if k in data and isinstance(data[k], list):
                data[k] = tuple(data[k])
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class RMSNormTorch(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class ReLU2MLPTorch(nn.Module):
    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_up(x)).pow(2))


class CanonK4Torch(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(4, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, L, _ = x.shape
        w = self.w.to(x.dtype)
        xp = F.pad(x, (0, 0, 3, 0))
        return (
            x
            + xp[:, 3 : 3 + L, :] * w[0]
            + xp[:, 2 : 2 + L, :] * w[1]
            + xp[:, 1 : 1 + L, :] * w[2]
            + xp[:, 0:L, :] * w[3]
        )

    def step_one(self, x_t: torch.Tensor, buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.w.to(x_t.dtype)
        y = (
            x_t
            + x_t * w[0]
            + buf[:, 2:3, :] * w[1]
            + buf[:, 1:2, :] * w[2]
            + buf[:, 0:1, :] * w[3]
        )
        new_buf = torch.cat([buf[:, 1:3, :], x_t], dim=1)
        return y, new_buf


def _tail_buf3_torch(x: torch.Tensor) -> torch.Tensor:
    B, T, D = x.shape
    if T >= 3:
        return x[:, T - 3 : T, :].clone()
    pad = torch.zeros((B, 3 - T, D), dtype=x.dtype, device=x.device)
    return torch.cat([pad, x], dim=1)


def _scatter_ring_torch(k: torch.Tensor, v: torch.Tensor, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
    B, H, T, D = k.shape
    rk = torch.zeros((B, H, W, D), dtype=k.dtype, device=k.device)
    rv = torch.zeros((B, H, W, D), dtype=v.dtype, device=v.device)
    start = max(0, T - W)
    pos = torch.arange(start, T, device=k.device)
    slots = pos % W
    rk[:, :, slots, :] = k[:, :, start:T, :]
    rv[:, :, slots, :] = v[:, :, start:T, :]
    return rk, rv


def _make_swa_mask_torch(L: int, W: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    row = torch.arange(L, device=device)[:, None]
    col = torch.arange(L, device=device)[None, :]
    allowed = (col <= row) & ((row - col) < W)
    zero = torch.tensor(0.0, dtype=dtype, device=device)
    neg = torch.tensor(-1e9, dtype=dtype, device=device)
    return torch.where(allowed, zero, neg)[None, None, :, :]


def _apply_rope_non_traditional(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    freqs = torch.outer(pos.float().reshape(-1), inv_freq.float().to(x.device))
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1).to(orig_dtype)


def _sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, mask: Optional[torch.Tensor]) -> torch.Tensor:
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


def _invert_unit_lower_tri_torch(A: torch.Tensor) -> torch.Tensor:
    *prefix, C, C2 = A.shape
    assert C == C2 and (C & (C - 1)) == 0, f"Chunk size must be power of 2, got {C}"
    T = torch.ones((*prefix, C, 1, 1), dtype=torch.float32, device=A.device)
    s = 1
    while s < C:
        n_blk = C // (2 * s)
        T_pair = T.reshape(*prefix, n_blk, 2, s, s)
        T00 = T_pair[..., 0, :, :]
        T11 = T_pair[..., 1, :, :]
        L10 = torch.stack(
            [
                A[..., (2 * k + 1) * s : (2 * k + 2) * s, (2 * k) * s : (2 * k + 1) * s]
                for k in range(n_blk)
            ],
            dim=-3,
        )
        T10 = -torch.matmul(T11, torch.matmul(L10, T00))
        Z01 = torch.zeros_like(T00)
        top = torch.cat([T00, Z01], dim=-1)
        bot = torch.cat([T10, T11], dim=-1)
        T = torch.cat([top, bot], dim=-2)
        s *= 2
    return T.squeeze(-3)


class FG2GDN2NegBranchTorch(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, d_head: int = 32, chunk_size: int = 32, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        hd = n_heads * d_head

        self.norm = RMSNormTorch(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, hd, bias=False)
        self.k_proj = nn.Linear(d_model, hd, bias=False)
        self.v_proj = nn.Linear(d_model, hd, bias=False)

        self.fg2_gate_alpha = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bk = nn.Linear(d_model, hd, bias=True)
        self.fg2_gate_bv = nn.Linear(d_model, hd, bias=True)

        self.out_norm = RMSNormTorch(hd, eps=eps)
        self.o_proj = nn.Linear(hd, d_model, bias=False)

        idx = torch.arange(chunk_size, dtype=torch.int64)
        self.register_buffer("_strict_lower", idx[:, None] > idx[None, :], persistent=False)
        self.register_buffer("_causal_lower", idx[:, None] >= idx[None, :], persistent=False)

    def _project_inputs(self, x: torch.Tensor):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(1, 2).float()
        k = self.k_proj(h).reshape(B, L, H, D).transpose(1, 2).float()
        v = self.v_proj(h).reshape(B, L, H, D).transpose(1, 2).float()
        q = q / (torch.sqrt((q * q).sum(dim=-1, keepdim=True)) + 1e-6)
        k = k / (torch.sqrt((k * k).sum(dim=-1, keepdim=True)) + 1e-6)

        alpha = torch.sigmoid(self.fg2_gate_alpha(h).transpose(1, 2).float())
        beta_k = 2.0 * torch.sigmoid(self.fg2_gate_bk(h).reshape(B, L, H, D).transpose(1, 2).float())
        beta_v = torch.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(1, 2).float())
        return q, k, v, alpha, beta_k, beta_v

    def forward_with_state(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v = self._project_inputs(x)
        e = beta_k * k
        z = beta_v * v

        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            e = F.pad(e, (0, 0, 0, pad))
            z = F.pad(z, (0, 0, 0, pad))
            alpha = F.pad(alpha, (0, pad), value=1.0)

        L_pad = L + pad
        N = L_pad // C
        H, D = self.n_heads, self.d_head
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        e = e.reshape(B, H, N, C, D)
        z = z.reshape(B, H, N, C, D)
        alpha = alpha.reshape(B, H, N, C)

        log_a = torch.log(torch.clamp(alpha, min=1e-4))
        g = torch.cumsum(log_a, dim=-1)
        gamma = torch.exp(g)
        g_diff = g[..., :, None] - g[..., None, :]
        zero_f = torch.tensor(0.0, dtype=torch.float32, device=x.device)
        Gamma_strict = torch.where(self._strict_lower, torch.exp(torch.where(self._strict_lower, torch.clamp(g_diff, max=0.0), zero_f)), zero_f)
        Gamma_causal = torch.where(self._causal_lower, torch.exp(torch.where(self._causal_lower, torch.clamp(g_diff, max=0.0), zero_f)), zero_f)

        ek = torch.matmul(e, k.transpose(-1, -2))
        A = Gamma_strict * ek
        T = _invert_unit_lower_tri_torch(A)

        W = torch.matmul(T, gamma[..., None] * e)
        U = torch.matmul(T, z)
        qk_g = torch.matmul(q, k.transpose(-1, -2)) * Gamma_causal

        g_end = g[..., -1:]
        gamma_end = torch.exp(g_end)[..., None]
        k_decay = k * torch.exp(torch.clamp(g_end - g, max=0.0))[..., None]

        S = torch.zeros((B, H, D, D), dtype=torch.float32, device=x.device)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - torch.matmul(W[:, :, c], S.transpose(-1, -2))
            o_c = torch.matmul(q[:, :, c] * gamma[:, :, c, :, None], S.transpose(-1, -2)) + torch.matmul(qk_g[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = gamma_end[:, :, c] * S + torch.matmul(u_tilde.transpose(-1, -2), k_decay[:, :, c])

        o_all = torch.stack(out_chunks, dim=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(1, 2).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.to(x.dtype))), S

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(x)[0]

    def step_one(self, x_t: torch.Tensor, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        H, D = self.n_heads, self.d_head
        h = self.norm(x_t)
        q = self.q_proj(h).reshape(1, H, D).float()
        k = self.k_proj(h).reshape(1, H, D).float()
        v = self.v_proj(h).reshape(1, H, D).float()
        q = q / (torch.sqrt((q * q).sum(dim=-1, keepdim=True)) + 1e-6)
        k = k / (torch.sqrt((k * k).sum(dim=-1, keepdim=True)) + 1e-6)

        alpha = torch.sigmoid(self.fg2_gate_alpha(h).reshape(1, H, 1, 1).float())
        beta_k = 2.0 * torch.sigmoid(self.fg2_gate_bk(h).reshape(1, H, D).float())
        beta_v = torch.sigmoid(self.fg2_gate_bv(h).reshape(1, H, D).float())

        e = beta_k * k
        z = beta_v * v
        se = (S * e[:, :, None, :]).sum(dim=-1)
        u_t = z - alpha[..., 0] * se
        S_new = alpha * S + u_t[:, :, :, None] * k[:, :, None, :]
        o_t = (S_new * q[:, :, None, :]).sum(dim=-1).reshape(1, 1, H * D)
        y_t = x_t + self.o_proj(self.out_norm(o_t.to(x_t.dtype)))
        return y_t, S_new


class VectorizedEngramModuleTorch(nn.Module):
    _P0 = (15485863, 32452843, 49979687, 67867967)
    _P1 = (86028121, 104395301, 122949823, 141650939)
    _Q0 = (160481183, 179424673, 198491317, 217645177)
    _Q1 = (236887691, 256203161, 275604541, 295075147)
    _Q2 = (314606869, 334214459, 353868013, 373587883)

    def __init__(
        self,
        d_model: int,
        d_emb_head: int = 24,
        bigram_sizes: Tuple[int, ...] = (16381, 16369, 16363, 16349),
        trigram_sizes: Tuple[int, ...] = (32749, 32719, 32717, 32713),
        eps: float = 1e-5,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_emb_head = d_emb_head
        all_sizes = tuple(bigram_sizes) + tuple(trigram_sizes)
        self.n_heads_engram = len(all_sizes)
        self.d_engram = self.n_heads_engram * d_emb_head
        self.total_slots = int(sum(all_sizes))

        self.engram_emb_table = nn.Embedding(self.total_slots, d_emb_head)
        self.w_k = nn.Linear(self.d_engram, d_model, bias=False)
        self.w_v = nn.Linear(self.d_engram, d_model, bias=False)

        self.h_norm = RMSNormTorch(d_model, eps=eps)
        self.k_norm = RMSNormTorch(d_model, eps=eps)
        self.v_norm = RMSNormTorch(d_model, eps=eps)
        self.engram_conv_w = nn.Parameter(torch.zeros(4, d_model))
        self.inv_sqrt_d = float(d_model) ** -0.5

        n2, n3 = len(bigram_sizes), len(trigram_sizes)
        offsets = np.cumsum([0] + list(all_sizes[:-1]), dtype=np.int64)
        self.register_buffer("_p0", torch.tensor(list(self._P0[:n2]) + list(self._Q0[:n3]), dtype=torch.int64), persistent=False)
        self.register_buffer("_p1", torch.tensor(list(self._P1[:n2]) + list(self._Q1[:n3]), dtype=torch.int64), persistent=False)
        self.register_buffer("_p2", torch.tensor([0] * n2 + list(self._Q2[:n3]), dtype=torch.int64), persistent=False)
        self.register_buffer("_mod", torch.tensor(all_sizes, dtype=torch.int64), persistent=False)
        self.register_buffer("_off", torch.tensor(offsets, dtype=torch.int64), persistent=False)

    def _lookup_vectorized(self, u0: torch.Tensor, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        t0 = (u0.unsqueeze(-1) * self._p0) & _MASK32
        t1 = (u1.unsqueeze(-1) * self._p1) & _MASK32
        t2 = (u2.unsqueeze(-1) * self._p2) & _MASK32
        h_all = (t0 ^ t1) ^ t2
        idx = torch.remainder(h_all, self._mod) + self._off
        return self.engram_emb_table(idx).reshape(*u0.shape, self.d_engram)

    def forward_with_state(self, h: torch.Tensor, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, L, _ = h.shape
        u0 = (token_ids.to(torch.int64) + 1) & _MASK32
        u_pad = F.pad(u0, (2, 0), value=0)
        u1 = u_pad[:, 1 : 1 + L]
        u2 = u_pad[:, 0:L]
        prev_u = u_pad[:, L : L + 2].clone()

        e_t = self._lookup_vectorized(u0, u1, u2).to(h.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        dot = (self.h_norm(h).float() * self.k_norm(k_e).float()).sum(dim=-1, keepdim=True)
        alpha = torch.sigmoid(dot * self.inv_sqrt_d).to(h.dtype)
        v_tilde = alpha * v_e

        vn = self.v_norm(v_tilde)
        conv_buf = _tail_buf3_torch(vn)
        w = self.engram_conv_w.to(h.dtype)
        xp = F.pad(vn, (0, 0, 3, 0))
        conv = (
            xp[:, 3 : 3 + L, :] * w[0]
            + xp[:, 2 : 2 + L, :] * w[1]
            + xp[:, 1 : 1 + L, :] * w[2]
            + xp[:, 0:L, :] * w[3]
        )
        return h + v_tilde + F.silu(conv), prev_u, conv_buf

    def forward(self, h: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(h, token_ids)[0]

    def step_one(
        self, h_t: torch.Tensor, tok_id: torch.Tensor, prev_u: torch.Tensor, conv_buf: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u0 = (tok_id.to(torch.int64) + 1) & _MASK32
        u1 = prev_u[:, 1:2]
        u2 = prev_u[:, 0:1]
        new_prev_u = torch.cat([u1, u0], dim=1)

        e_t = self._lookup_vectorized(u0, u1, u2).to(h_t.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        dot = (self.h_norm(h_t).float() * self.k_norm(k_e).float()).sum(dim=-1, keepdim=True)
        alpha = torch.sigmoid(dot * self.inv_sqrt_d).to(h_t.dtype)
        v_tilde = alpha * v_e

        vn = self.v_norm(v_tilde)
        w = self.engram_conv_w.to(h_t.dtype)
        conv = (
            vn * w[0]
            + conv_buf[:, 2:3, :] * w[1]
            + conv_buf[:, 1:2, :] * w[2]
            + conv_buf[:, 0:1, :] * w[3]
        )
        new_conv_buf = torch.cat([conv_buf[:, 1:3, :], vn], dim=1)
        return h_t + v_tilde + F.silu(conv), new_prev_u, new_conv_buf


class FairLocalSWABlockTorch(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        rope_theta: float = 10000.0,
        use_v_res: bool = False,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.use_v_res = use_v_res

        self.norm1 = RMSNormTorch(d_model, eps=eps)
        self.canon_a = CanonK4Torch(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.q_norm = RMSNormTorch(self.d_head, eps=eps)
        self.k_norm = RMSNormTorch(self.d_head, eps=eps)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        if use_v_res:
            self.v_res_logit = nn.Parameter(torch.full((1, n_kv_heads, 1, 1), -2.0))

        self.norm2 = RMSNormTorch(d_model, eps=eps)
        self.canon_c = CanonK4Torch(d_model)
        self.ffn = ReLU2MLPTorch(d_model, d_ffn)

        half = self.d_head // 2
        inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, half, dtype=torch.float32) * (2.0 / self.d_head)))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)

    def forward(
        self, x: torch.Tensor, swa_mask: torch.Tensor, v0: Optional[torch.Tensor] = None, return_v: bool = False
    ):
        B, T, D = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.canon_a(self.norm1(x))
        q = _apply_rope_non_traditional(self.q_norm(self.q_proj(h).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)), pos, self._inv_freq)
        k = _apply_rope_non_traditional(self.k_norm(self.k_proj(h).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)), pos, self._inv_freq)
        v = self.v_proj(h).reshape(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v_raw = v
        if self.use_v_res and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = _sdpa_gqa(q, k, v, scale=self.scale, mask=swa_mask)
        g = torch.sigmoid(self.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + self.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return (x, v_raw) if return_v else x


class FairGlobalNoPEBlockTorch(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int, eps: float = 1e-5):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = RMSNormTorch(d_model, eps=eps)
        self.canon_a = CanonK4Torch(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = RMSNormTorch(self.d_head, eps=eps)
        self.ssmax_s = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.5))
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.norm2 = RMSNormTorch(d_model, eps=eps)
        self.canon_c = CanonK4Torch(d_model)
        self.ffn = ReLU2MLPTorch(d_model, d_ffn)

    def forward(
        self, x: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, g_mask: torch.Tensor, log_pos: torch.Tensor
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.canon_a(self.norm1(x))
        q = self.q_norm(self.q_proj(h).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2))
        q = q * (1.0 + F.softplus(self.ssmax_s.float()) * log_pos).to(q.dtype)
        out = _sdpa_gqa(q, k_all, v_all, scale=self.scale, mask=g_mask)
        g = torch.sigmoid(self.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + self.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        return x + self.ffn(self.canon_c(self.norm2(x)))


class BReCDM6LV250MTorch(nn.Module):
    """Standalone PyTorch BReC-DM6L-v2-50M (60,426,449 inference params / 51,001,169 active)."""

    def __init__(self, cfg: BReCDM6LV2TorchConfig, vocab_bytes_np: Optional[np.ndarray] = None):
        super().__init__()
        self.cfg = cfg
        eps = cfg.rms_norm_eps
        d_head = cfg.d_model // cfg.n_heads

        if vocab_bytes_np is None:
            vb = torch.full((cfg.vocab_size, cfg.max_token_bytes), 256, dtype=torch.int32)
        else:
            vb = torch.tensor(vocab_bytes_np, dtype=torch.int32)
        self.register_buffer("_vocab_bytes", vb, persistent=True)

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)
        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha_logit = nn.Parameter(torch.zeros(1))

        self.local_0 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False, eps=eps)
        self.fg2_branch = FG2GDN2NegBranchTorch(cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=cfg.fg2_chunk_size, eps=eps)
        self.local_1 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True, eps=eps)

        self.global_kv_norm = RMSNormTorch(cfg.d_model, eps=eps)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = RMSNormTorch(d_head, eps=eps)
        self.global_v_res_logit = nn.Parameter(torch.full((1, cfg.n_kv_heads, 1, 1), -2.0))
        self.sink_k = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, d_head))
        self.sink_v = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, d_head))

        self.global_2 = FairGlobalNoPEBlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, eps=eps)
        self.engram_g2 = VectorizedEngramModuleTorch(
            cfg.d_model, d_emb_head=cfg.engram_d_emb_head, bigram_sizes=cfg.engram_bigram_sizes, trigram_sizes=cfg.engram_trigram_sizes, eps=eps
        )
        self.local_3 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True, eps=eps)
        self.global_4 = FairGlobalNoPEBlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, eps=eps)
        self.engram_g4 = VectorizedEngramModuleTorch(
            cfg.d_model, d_emb_head=cfg.engram_d_emb_head, bigram_sizes=cfg.engram_bigram_sizes, trigram_sizes=cfg.engram_trigram_sizes, eps=eps
        )
        self.local_5 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True, eps=eps)
        self.core_norm = RMSNormTorch(cfg.d_model, eps=eps)

    def effective_char_alpha(self) -> torch.Tensor:
        return 2.0 * torch.sigmoid(self.char_alpha_logit.float())

    def compute_effective_embeddings(self) -> torch.Tensor:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes.long()).reshape(V, P * self.cfg.d_char)
        ca = self.effective_char_alpha().to(c.dtype)
        e_char = self.char_up(F.silu(self.char_down(c))) * ca
        return e_id + e_char

    def _build_global_kv_nope(self, h: torch.Tensor, v0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).reshape(B, L, n_kv, dh).transpose(1, 2))
        gv = self.global_v_proj(hn).reshape(B, L, n_kv, dh).transpose(1, 2)
        lam = torch.sigmoid(self.global_v_res_logit).to(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, L = token_ids.shape
        device = token_ids.device
        e_eff = self.compute_effective_embeddings()
        x = F.embedding(token_ids.long(), e_eff)

        swa_mask = _make_swa_mask_torch(L, self.cfg.swa_window, dtype=x.dtype, device=device)
        h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
        h = self.fg2_branch(h)
        h = self.local_1(h, swa_mask=swa_mask, v0=v0)

        gk, gv = self._build_global_kv_nope(h, v0)
        sk = self.sink_k.to(gk.dtype).expand(B, -1, -1, -1)
        sv = self.sink_v.to(gv.dtype).expand(B, -1, -1, -1)
        k_all = torch.cat([sk, gk], dim=2)
        v_all = torch.cat([sv, gv], dim=2)

        row = torch.arange(L, device=device)[:, None]
        col = torch.arange(L + 1, device=device)[None, :]
        zero = torch.tensor(0.0, dtype=x.dtype, device=device)
        neg = torch.tensor(-1e9, dtype=x.dtype, device=device)
        g_mask = torch.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = torch.log1p(torch.arange(L, dtype=torch.float32, device=device)[None, None, :, None] / 128.0)

        h = self.global_2(h, k_all, v_all, g_mask, log_pos)
        h = self.engram_g2(h, token_ids)
        h = self.local_3(h, swa_mask=swa_mask, v0=v0)
        h = self.global_4(h, k_all, v_all, g_mask, log_pos)
        h = self.engram_g4(h, token_ids)
        h = self.local_5(h, swa_mask=swa_mask, v0=v0)
        return self.core_norm(h) @ e_eff.T


class StaticBReCDM6LV2TorchEngine:
    def __init__(self, model: BReCDM6LV250MTorch, global_cap: int = 13312):
        self.model = model
        self.cfg = model.cfg
        self.W = int(model.cfg.swa_window)
        self.cap = int(global_cap)
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        self.device = next(model.parameters()).device
        with torch.no_grad():
            self.e_eff = model.compute_effective_embeddings().detach()

    @torch.no_grad()
    def _prefill_local(self, block: FairLocalSWABlockTorch, x: torch.Tensor, swa_mask: torch.Tensor, v0: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        pos = torch.arange(T, device=x.device)
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3_torch(h_n1)
        h = block.canon_a(h_n1)
        q = _apply_rope_non_traditional(block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(1, 2)), pos, block._inv_freq)
        k = _apply_rope_non_traditional(block.k_norm(block.k_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(1, 2)), pos, block._inv_freq)
        v = block.v_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(1, 2)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = torch.sigmoid(block.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = _sdpa_gqa(q, k, v, scale=block.scale, mask=swa_mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3_torch(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = _scatter_ring_torch(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    @torch.no_grad()
    def _prefill_global(
        self, block: FairGlobalNoPEBlockTorch, x: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, g_mask: torch.Tensor, log_pos: torch.Tensor
    ):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3_torch(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(1, 2))
        q = q * (1.0 + F.softplus(block.ssmax_s.float()) * log_pos).to(q.dtype)
        out = _sdpa_gqa(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3_torch(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

    @torch.no_grad()
    def _step_local(
        self, block: FairLocalSWABlockTorch, x: torch.Tensor, rk: torch.Tensor, rv: torch.Tensor, pos: int, b_ca: torch.Tensor, b_cc: torch.Tensor, v0: Optional[torch.Tensor] = None
    ):
        D = self.cfg.d_model
        pos_t = torch.tensor([pos], device=x.device)
        h_n1 = block.norm1(x)
        h, n_ca = block.canon_a.step_one(h_n1, b_ca)
        q = _apply_rope_non_traditional(block.q_norm(block.q_proj(h).reshape(1, 1, block.n_heads, block.d_head).transpose(1, 2)), pos_t, block._inv_freq)
        k = _apply_rope_non_traditional(block.k_norm(block.k_proj(h).reshape(1, 1, block.n_kv_heads, block.d_head).transpose(1, 2)), pos_t, block._inv_freq)
        v = block.v_proj(h).reshape(1, 1, block.n_kv_heads, block.d_head).transpose(1, 2)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = torch.sigmoid(block.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        slot = pos % self.W
        rk[:, :, slot : slot + 1, :] = k
        rv[:, :, slot : slot + 1, :] = v
        k_use = rk if (pos + 1 >= self.W) else rk[:, :, : pos + 1, :]
        v_use = rv if (pos + 1 >= self.W) else rv[:, :, : pos + 1, :]
        out = _sdpa_gqa(q, k_use, v_use, scale=block.scale, mask=None)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(1, 1, D))
        h_n2 = block.norm2(x)
        hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
        x = x + block.ffn(hc)
        return x, n_ca, n_cc, v_raw

    @torch.no_grad()
    def _step_global(
        self, block: FairGlobalNoPEBlockTorch, x: torch.Tensor, k_use: torch.Tensor, v_use: torch.Tensor, pos: int, b_ca: torch.Tensor, b_cc: torch.Tensor
    ):
        D = self.cfg.d_model
        h_n1 = block.norm1(x)
        h, n_ca = block.canon_a.step_one(h_n1, b_ca)
        q = block.q_norm(block.q_proj(h).reshape(1, 1, block.n_heads, block.d_head).transpose(1, 2))
        log_p = math.log1p(float(pos) / 128.0)
        q = q * (1.0 + F.softplus(block.ssmax_s.float()) * log_p).to(q.dtype)
        out = _sdpa_gqa(q, k_use, v_use, scale=block.scale, mask=None)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(1, 1, D))
        h_n2 = block.norm2(x)
        hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
        return x + block.ffn(hc), n_ca, n_cc

    @torch.no_grad()
    def prefill(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        m = self.model
        token_ids = token_ids.to(self.device)
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = F.embedding(token_ids.long(), self.e_eff)
        swa_mask = _make_swa_mask_torch(T, self.W, dtype=x.dtype, device=self.device)

        h, rk0, rv0, b0, b1, v0 = self._prefill_local(m.local_0, x, swa_mask, v0=None)
        h, fg2_s = m.fg2_branch.forward_with_state(h)
        h, rk1, rv1, b2, b3, _ = self._prefill_local(m.local_1, h, swa_mask, v0=v0)

        gk_t, gv_t = m._build_global_kv_nope(h, v0)
        glb_k = torch.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gk_t.dtype, device=self.device)
        glb_v = torch.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gv_t.dtype, device=self.device)
        glb_k[:, :, 0:1, :] = m.sink_k.to(gk_t.dtype)
        glb_v[:, :, 0:1, :] = m.sink_v.to(gv_t.dtype)
        glb_k[:, :, 1 : T + 1, :] = gk_t
        glb_v[:, :, 1 : T + 1, :] = gv_t

        k_all = glb_k[:, :, : T + 1, :]
        v_all = glb_v[:, :, : T + 1, :]
        row = torch.arange(T, device=self.device)[:, None]
        col = torch.arange(T + 1, device=self.device)[None, :]
        zero = torch.tensor(0.0, dtype=x.dtype, device=self.device)
        neg = torch.tensor(-1e9, dtype=x.dtype, device=self.device)
        g_mask = torch.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = torch.log1p(torch.arange(T, dtype=torch.float32, device=self.device)[None, None, :, None] / 128.0)

        h, b4, b5 = self._prefill_global(m.global_2, h, k_all, v_all, g_mask, log_pos)
        h, eng_u2, eng_cb2 = m.engram_g2.forward_with_state(h, token_ids)
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        h, eng_u4, eng_cb4 = m.engram_g4.forward_with_state(h, token_ids)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)

        logits = m.core_norm(h) @ self.e_eff.T
        state = {
            "rk": [rk0, rk1, rk3, rk5],
            "rv": [rv0, rv1, rv3, rv5],
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11],
            "fg2_s": fg2_s,
            "eng_u2": eng_u2,
            "eng_cb2": eng_cb2,
            "eng_u4": eng_u4,
            "eng_cb4": eng_cb4,
            "offset": T,
        }
        return logits, state

    @torch.no_grad()
    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> torch.Tensor:
        m = self.model
        pos = state["offset"]
        assert pos < self.cap, f"Decode offset {pos} reached cap {self.cap}"
        tok_t = torch.tensor([[tok_id]], dtype=torch.int64, device=self.device)
        x = F.embedding(tok_t, self.e_eff)
        rk, rv, cb = state["rk"], state["rv"], state["cbuf"]

        h, cb[0], cb[1], v0 = self._step_local(m.local_0, x, rk[0], rv[0], pos, cb[0], cb[1], v0=None)
        h, state["fg2_s"] = m.fg2_branch.step_one(h, state["fg2_s"])
        h, cb[2], cb[3], _ = self._step_local(m.local_1, h, rk[1], rv[1], pos, cb[2], cb[3], v0=v0)

        gk, gv = m._build_global_kv_nope(h, v0)
        slot_pos = pos + 1
        state["glb_k"][:, :, slot_pos : slot_pos + 1, :] = gk
        state["glb_v"][:, :, slot_pos : slot_pos + 1, :] = gv
        k_use = state["glb_k"][:, :, : slot_pos + 1, :]
        v_use = state["glb_v"][:, :, : slot_pos + 1, :]

        h, cb[4], cb[5] = self._step_global(m.global_2, h, k_use, v_use, pos, cb[4], cb[5])
        h, state["eng_u2"], state["eng_cb2"] = m.engram_g2.step_one(h, tok_t, state["eng_u2"], state["eng_cb2"])
        h, cb[6], cb[7], _ = self._step_local(m.local_3, h, rk[2], rv[2], pos, cb[6], cb[7], v0=v0)
        h, cb[8], cb[9] = self._step_global(m.global_4, h, k_use, v_use, pos, cb[8], cb[9])
        h, state["eng_u4"], state["eng_cb4"] = m.engram_g4.step_one(h, tok_t, state["eng_u4"], state["eng_cb4"])
        h, cb[10], cb[11], _ = self._step_local(m.local_5, h, rk[3], rv[3], pos, cb[10], cb[11], v0=v0)

        logits = (m.core_norm(h) @ self.e_eff.T)[0, 0]
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int) -> float:
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_bytes = self.cfg.fg2_heads * self.cfg.fg2_d_head * self.cfg.fg2_d_head * 4
        engram_bytes = 2 * (3 * self.cfg.d_model * 2 + 8)
        return round((kv_bytes + canon_bytes + fg2_bytes + engram_bytes) / 1024.0, 2)
