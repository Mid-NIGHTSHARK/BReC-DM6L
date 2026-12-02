"""
Standalone PyTorch implementation of BReC-DM6L-50M (and BReC-DM6L family) with exact MLX parity.
Supports:
  - Batched forward pass (`model(token_ids)`) for TorchTPU / CUDA / CPU training & evaluation
  - `StaticBReCDM6LTorchEngine` for O(1) incremental KV/ring/Canon/FG2 decode
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BReCDM6LTorchConfig:
    name: str = "brec-dm6l-50m"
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
    rms_norm_eps: float = 1e-5

    @classmethod
    def from_json(cls, path: Path) -> "BReCDM6LTorchConfig":
        data = json.loads(Path(path).read_text())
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


def _apply_rope_non_traditional(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """
    Matches MLX `nn.RoPE(..., traditional=False)` where pairs are (x[..., :D//2], x[..., D//2:]).
    x: (B, H, L, D), pos: (L,) or scalar tensor, inv_freq: (D//2,)
    """
    orig_dtype = x.dtype
    xf = x.float()
    freqs = torch.outer(pos.float().reshape(-1), inv_freq.float())  # (L, D//2)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat([y1, y2], dim=-1).to(orig_dtype)


def _sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, mask: torch.Tensor) -> torch.Tensor:
    """Exact GQA scaled dot-product attention with additive mask."""
    n_h = q.shape[1]
    n_kv = k.shape[1]
    if n_h != n_kv:
        rep = n_h // n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale + mask.float()
    attn = F.softmax(scores, dim=-1).to(q.dtype)
    return torch.matmul(attn, v)


class DecoupledFG2DeltaBranchTorch(nn.Module):
    """Exact PyTorch port of DecoupledFG2DeltaBranchV14 (chunkwise-WY prefill + O(1) decode)."""

    def __init__(self, d_model: int, n_heads: int = 8, d_head: int = 32, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = RMSNormTorch(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)
        self.fg2_gate_alpha = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bk = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bv = nn.Linear(d_model, n_heads, bias=True)
        self.out_norm = RMSNormTorch(inner)
        self.o_proj = nn.Linear(inner, d_model, bias=False)

        eye = torch.eye(chunk_size, dtype=torch.float32)
        tril_strict = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=-1)
        tril_causal = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=0)
        self.register_buffer("_eye", eye, persistent=False)
        self.register_buffer("_strict_lower", tril_strict, persistent=False)
        self.register_buffer("_causal_lower", tril_causal, persistent=False)

    def _project_inputs(self, x: torch.Tensor):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).view(B, L, H, D).transpose(1, 2).float()
        k = self.k_proj(h).view(B, L, H, D).transpose(1, 2).float()
        v = self.v_proj(h).view(B, L, H, D).transpose(1, 2).float()
        q = q / (torch.sqrt((q * q).sum(dim=-1, keepdim=True)) + 1e-6)
        k = k / (torch.sqrt((k * k).sum(dim=-1, keepdim=True)) + 1e-6)
        alpha = torch.sigmoid(self.fg2_gate_alpha(h).transpose(1, 2).float())
        beta_k = torch.sigmoid(self.fg2_gate_bk(h).transpose(1, 2).float())
        beta_v = torch.sigmoid(self.fg2_gate_bv(h).transpose(1, 2).float())
        return q, k, v, alpha, beta_k, beta_v

    def forward_with_state(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v = self._project_inputs(x)
        if pad > 0:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            v = F.pad(v, (0, 0, 0, pad))
            alpha = F.pad(alpha, (0, pad), value=1.0)
            beta_k = F.pad(beta_k, (0, pad), value=0.0)
            beta_v = F.pad(beta_v, (0, pad), value=0.0)

        L_pad = L + pad
        N = L_pad // C
        H, D = self.n_heads, self.d_head
        q = q.view(B, H, N, C, D)
        k = k.view(B, H, N, C, D)
        v = v.view(B, H, N, C, D)
        alpha = alpha.view(B, H, N, C)
        beta_k = beta_k.view(B, H, N, C)
        beta_v = beta_v.view(B, H, N, C)

        log_a = torch.log(torch.clamp(alpha, min=1e-4))
        g = torch.cumsum(log_a, dim=-1)
        gamma = torch.exp(g)
        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        Gamma_strict = torch.where(
            self._strict_lower,
            torch.exp(torch.where(self._strict_lower, torch.clamp(g_diff, max=0.0), torch.zeros_like(g_diff))),
            torch.zeros_like(g_diff),
        )
        Gamma_causal = torch.where(
            self._causal_lower,
            torch.exp(torch.where(self._causal_lower, torch.clamp(g_diff, max=0.0), torch.zeros_like(g_diff))),
            torch.zeros_like(g_diff),
        )

        kk = torch.matmul(k, k.transpose(-1, -2))
        A = (beta_k.unsqueeze(-1) * Gamma_strict) * kk

        I = self._eye
        T = I - A
        P = torch.matmul(A, A)
        T = torch.matmul(T, I + P)
        P = torch.matmul(P, P)
        T = torch.matmul(T, I + P)
        P = torch.matmul(P, P)
        T = torch.matmul(T, I + P)
        P = torch.matmul(P, P)
        T = torch.matmul(T, I + P)

        W = torch.matmul(T, (gamma * beta_k).unsqueeze(-1) * k)
        U = torch.matmul(T, beta_v.unsqueeze(-1) * v)
        qk_g = torch.matmul(q, k.transpose(-1, -2)) * Gamma_causal

        g_end = g[..., -1:]
        gamma_end = torch.exp(g_end).unsqueeze(-1)
        k_decay = k * torch.exp(torch.clamp(g_end - g, max=0.0)).unsqueeze(-1)

        S = torch.zeros(B, H, D, D, dtype=torch.float32, device=x.device)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - torch.matmul(W[:, :, c], S.transpose(-1, -2))
            o_c = torch.matmul(q[:, :, c] * gamma[:, :, c].unsqueeze(-1), S.transpose(-1, -2)) + torch.matmul(qk_g[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = gamma_end[:, :, c] * S + torch.matmul(u_tilde.transpose(-1, -2), k_decay[:, :, c])

        o_all = torch.stack(out_chunks, dim=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(1, 2).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.to(x.dtype))), S

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_state(x)[0]

    def step_one(self, x_t: torch.Tensor, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x_t)
        q = self.q_proj(h).view(1, self.n_heads, self.d_head).float()
        k = self.k_proj(h).view(1, self.n_heads, self.d_head).float()
        v = self.v_proj(h).view(1, self.n_heads, self.d_head).float()
        q = q / (torch.sqrt((q * q).sum(dim=-1, keepdim=True)) + 1e-6)
        k = k / (torch.sqrt((k * k).sum(dim=-1, keepdim=True)) + 1e-6)

        alpha = torch.sigmoid(self.fg2_gate_alpha(h).view(1, self.n_heads, 1, 1).float())
        beta_k = torch.sigmoid(self.fg2_gate_bk(h).view(1, self.n_heads, 1, 1).float())
        beta_v = torch.sigmoid(self.fg2_gate_bv(h).view(1, self.n_heads, 1, 1).float())

        sk = (S * k.unsqueeze(2)).sum(dim=-1)
        u_t = beta_v[..., 0] * v - (alpha * beta_k)[..., 0] * sk
        S_new = alpha * S + u_t.unsqueeze(-1) * k.unsqueeze(2)
        o_t = (S_new * q.unsqueeze(2)).sum(dim=-1).reshape(1, 1, self.n_heads * self.d_head)
        y_t = x_t + self.o_proj(self.out_norm(o_t.to(x_t.dtype)))
        return y_t, S_new


class FairLocalSWABlockTorch(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int, rope_theta: float = 10000.0, use_v_res: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.use_v_res = bool(use_v_res)

        self.norm1 = RMSNormTorch(d_model)
        self.canon_a = CanonK4Torch(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.q_norm = RMSNormTorch(self.d_head)
        self.k_norm = RMSNormTorch(self.d_head)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        if self.use_v_res:
            self.v_res_logit = nn.Parameter(torch.full((1, n_kv_heads, 1, 1), -2.0))

        self.norm2 = RMSNormTorch(d_model)
        self.canon_c = CanonK4Torch(d_model)
        self.ffn = ReLU2MLPTorch(d_model, d_ffn)

        half = self.d_head // 2
        inv_freq = 1.0 / (float(rope_theta) ** (torch.arange(0, half, dtype=torch.float32) * (2.0 / self.d_head)))
        self.register_buffer("_inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, swa_mask: torch.Tensor, v0: Optional[torch.Tensor] = None, return_v: bool = False):
        B, L, D = x.shape
        h = self.canon_a(self.norm1(x))
        pos = torch.arange(L, device=x.device, dtype=torch.float32)
        q = _apply_rope_non_traditional(self.q_norm(self.q_proj(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)), pos, self._inv_freq)
        k = _apply_rope_non_traditional(self.k_norm(self.k_proj(h).view(B, L, self.n_kv_heads, self.d_head).transpose(1, 2)), pos, self._inv_freq)
        v = self.v_proj(h).view(B, L, self.n_kv_heads, self.d_head).transpose(1, 2)
        v_raw = v
        if self.use_v_res and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = _sdpa_gqa(q, k, v, self.scale, swa_mask)
        g = torch.sigmoid(self.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        out = (out * g).transpose(1, 2).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return (x, v_raw) if return_v else x


class FairGlobalNoPEBlockTorch(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = RMSNormTorch(d_model)
        self.canon_a = CanonK4Torch(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = RMSNormTorch(self.d_head)
        self.ssmax_s = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.5))
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.norm2 = RMSNormTorch(d_model)
        self.canon_c = CanonK4Torch(d_model)
        self.ffn = ReLU2MLPTorch(d_model, d_ffn)

    def forward(self, x: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, g_mask: torch.Tensor, log_pos: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.canon_a(self.norm1(x))
        q = self.q_norm(self.q_proj(h).view(B, L, self.n_heads, self.d_head).transpose(1, 2))
        q = q * (1.0 + F.softplus(self.ssmax_s) * log_pos).to(q.dtype)
        out = _sdpa_gqa(q, k_all, v_all, self.scale, g_mask)
        g = torch.sigmoid(self.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        out = (out * g).transpose(1, 2).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return x


class BReCDM6L50MTorch(nn.Module):
    """Exact PyTorch port of BReCDM6L50MModel (50.61M Dual-Memory 6L + CharHead-16k)."""

    def __init__(self, cfg: BReCDM6LTorchConfig, vocab_bytes_np: Optional[np.ndarray] = None):
        super().__init__()
        self.cfg = cfg
        d_head = cfg.d_model // cfg.n_heads
        if vocab_bytes_np is None:
            vocab_bytes_np = np.full((cfg.vocab_size, cfg.max_token_bytes), 256, dtype=np.int64)
        self.register_buffer("_vocab_bytes", torch.from_numpy(vocab_bytes_np.astype(np.int64)), persistent=True)

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)
        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha_logit = nn.Parameter(torch.zeros(1))

        self.fg2_branch = DecoupledFG2DeltaBranchTorch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=cfg.fg2_chunk_size
        )

        self.local_0 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        self.local_1 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.local_3 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.local_5 = FairLocalSWABlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.global_kv_norm = RMSNormTorch(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = RMSNormTorch(d_head)
        self.global_v_res_logit = nn.Parameter(torch.full((1, cfg.n_kv_heads, 1, 1), -2.0))
        self.sink_k = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, d_head))
        self.sink_v = nn.Parameter(torch.zeros(1, cfg.n_kv_heads, 1, d_head))

        self.global_2 = FairGlobalNoPEBlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.global_4 = FairGlobalNoPEBlockTorch(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)

        self.core_norm = RMSNormTorch(cfg.d_model)

    def effective_char_alpha(self) -> torch.Tensor:
        return 2.0 * torch.sigmoid(self.char_alpha_logit.float())

    def compute_effective_embeddings(self) -> torch.Tensor:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        ca = self.effective_char_alpha().to(c.dtype)
        e_char = self.char_up(F.silu(self.char_down(c))) * ca
        return e_id + e_char

    def _build_global_kv_nope(self, h: torch.Tensor, v0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).view(B, L, n_kv, dh).transpose(1, 2))
        gv = self.global_v_proj(hn).view(B, L, n_kv, dh).transpose(1, 2)
        lam = torch.sigmoid(self.global_v_res_logit).to(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def _make_swa_mask(self, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        row = torch.arange(L, device=device).unsqueeze(1)
        col = torch.arange(L, device=device).unsqueeze(0)
        valid = (col <= row) & (row - col < self.cfg.swa_window)
        mask = torch.where(valid, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), -1e9, device=device, dtype=dtype))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward_hidden(self, token_ids: torch.Tensor, e_eff: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]
        swa_mask = self._make_swa_mask(L, x.device, x.dtype)

        h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
        h = self.fg2_branch(h)
        h = self.local_1(h, swa_mask=swa_mask, v0=v0)

        gk, gv = self._build_global_kv_nope(h, v0)
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        sk = self.sink_k.to(gk.dtype).expand(B, n_kv, 1, dh)
        sv = self.sink_v.to(gv.dtype).expand(B, n_kv, 1, dh)
        k_all = torch.cat([sk, gk], dim=2)
        v_all = torch.cat([sv, gv], dim=2)

        row = torch.arange(L, device=x.device).unsqueeze(1)
        col = torch.arange(L + 1, device=x.device).unsqueeze(0)
        g_mask = torch.where(
            col <= (row + 1),
            torch.zeros(1, device=x.device, dtype=x.dtype),
            torch.full((1,), -1e9, device=x.device, dtype=x.dtype),
        ).unsqueeze(0).unsqueeze(0)
        log_pos = torch.log1p(torch.arange(L, device=x.device, dtype=torch.float32) / 128.0).view(1, 1, L, 1)

        h = self.local_3(self.global_2(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
        h = self.local_5(self.global_4(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
        return self.core_norm(h), e_eff

    def forward(self, token_ids: torch.Tensor, e_eff: Optional[torch.Tensor] = None) -> torch.Tensor:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff)
        return torch.matmul(h, e_eff.T)


class StaticBReCDM6LTorchEngine:
    """Incremental O(1) KV/ring/Canon/FG2 PyTorch decode engine matching StaticBReCDM6LEngine."""

    def __init__(self, model: BReCDM6L50MTorch, global_cap: int = 16384):
        self.model = model
        self.cfg = model.cfg
        self.W = int(model.cfg.swa_window)
        self.cap = int(global_cap)
        with torch.no_grad():
            self.e_eff = model.compute_effective_embeddings().detach()
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        self.device = self.e_eff.device
        self.dtype = self.e_eff.dtype

    @staticmethod
    def _tail_buf3(x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        if T >= 3:
            return x[:, T - 3 : T, :]
        return F.pad(x, (0, 0, 3 - T, 0))

    @staticmethod
    def _scatter_ring(k: torch.Tensor, v: torch.Tensor, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B, n_kv, T, dh = k.shape
        if T <= W:
            rk = torch.zeros(B, n_kv, W, dh, dtype=k.dtype, device=k.device)
            rv = torch.zeros(B, n_kv, W, dh, dtype=v.dtype, device=v.device)
            rk[:, :, :T, :] = k
            rv[:, :, :T, :] = v
            return rk, rv
        start = T - W
        tail_k = k[:, :, start:T, :]
        tail_v = v[:, :, start:T, :]
        order = torch.tensor([(s - start) % W for s in range(W)], dtype=torch.long, device=k.device)
        return tail_k.index_select(2, order), tail_v.index_select(2, order)

    def _prefill_local(self, block: FairLocalSWABlockTorch, x: torch.Tensor, swa_mask: torch.Tensor, v0: Optional[torch.Tensor] = None):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = self._tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        q = _apply_rope_non_traditional(block.q_norm(block.q_proj(h).view(B, T, block.n_heads, block.d_head).transpose(1, 2)), pos, block._inv_freq)
        k = _apply_rope_non_traditional(block.k_norm(block.k_proj(h).view(B, T, block.n_kv_heads, block.d_head).transpose(1, 2)), pos, block._inv_freq)
        v = block.v_proj(h).view(B, T, block.n_kv_heads, block.d_head).transpose(1, 2)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = torch.sigmoid(block.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = _sdpa_gqa(q, k, v, block.scale, swa_mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = self._tail_buf3(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = self._scatter_ring(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    def _prefill_global(self, block: FairGlobalNoPEBlockTorch, x: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, g_mask: torch.Tensor, log_pos: torch.Tensor):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = self._tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).view(B, T, block.n_heads, block.d_head).transpose(1, 2))
        q = q * (1.0 + F.softplus(block.ssmax_s) * log_pos).to(q.dtype)
        out = _sdpa_gqa(q, k_all, v_all, block.scale, g_mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = self._tail_buf3(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

    def _local_step(self, block: FairLocalSWABlockTorch, x: torch.Tensor, rk: torch.Tensor, rv: torch.Tensor, pos: int, b_ca: torch.Tensor, b_cc: torch.Tensor, v0: Optional[torch.Tensor] = None):
        h_n1 = block.norm1(x)
        h, n_ca = block.canon_a.step_one(h_n1, b_ca)
        pos_t = torch.tensor([pos], device=x.device, dtype=torch.float32)
        q = _apply_rope_non_traditional(block.q_norm(block.q_proj(h).view(1, 1, block.n_heads, block.d_head).transpose(1, 2)), pos_t, block._inv_freq)
        k = _apply_rope_non_traditional(block.k_norm(block.k_proj(h).view(1, 1, block.n_kv_heads, block.d_head).transpose(1, 2)), pos_t, block._inv_freq)
        v = block.v_proj(h).view(1, 1, block.n_kv_heads, block.d_head).transpose(1, 2)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = torch.sigmoid(block.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        slot = pos % self.W
        rk[:, :, slot : slot + 1, :] = k
        rv[:, :, slot : slot + 1, :] = v
        if pos >= self.W - 1:
            k_win, v_win = rk, rv
        else:
            k_win, v_win = rk[:, :, : pos + 1, :], rv[:, :, : pos + 1, :]
        mask = torch.zeros(1, 1, 1, k_win.shape[2], device=x.device, dtype=x.dtype)
        out = _sdpa_gqa(q, k_win, v_win, block.scale, mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(1, 1, self.cfg.d_model))
        h_n2 = block.norm2(x)
        hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
        x = x + block.ffn(hc)
        return x, rk, rv, n_ca, n_cc, v_raw

    def _global_step(self, block: FairGlobalNoPEBlockTorch, x: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, pos: int, b_ca: torch.Tensor, b_cc: torch.Tensor):
        h_n1 = block.norm1(x)
        h, n_ca = block.canon_a.step_one(h_n1, b_ca)
        q = block.q_norm(block.q_proj(h).view(1, 1, block.n_heads, block.d_head).transpose(1, 2))
        log_p = math.log1p(float(pos) / 128.0)
        q = q * (1.0 + F.softplus(block.ssmax_s) * log_p).to(q.dtype)
        mask = torch.zeros(1, 1, 1, k_all.shape[2], device=x.device, dtype=x.dtype)
        out = _sdpa_gqa(q, k_all, v_all, block.scale, mask)
        g = torch.sigmoid(block.attn_gate(h)).transpose(1, 2).unsqueeze(-1)
        x = x + block.o_proj((out * g).transpose(1, 2).reshape(1, 1, self.cfg.d_model))
        h_n2 = block.norm2(x)
        hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
        x = x + block.ffn(hc)
        return x, n_ca, n_cc

    @torch.no_grad()
    def prefill(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        swa_mask = m._make_swa_mask(T, x.device, x.dtype)

        h, rk0, rv0, b0, b1, v0 = self._prefill_local(m.local_0, x, swa_mask, v0=None)
        h, fg2_s = m.fg2_branch.forward_with_state(h)
        h, rk1, rv1, b2, b3, _ = self._prefill_local(m.local_1, h, swa_mask, v0=v0)

        gk_t, gv_t = m._build_global_kv_nope(h, v0)
        glb_k = torch.zeros(1, self.n_kv, self.cap + 1, self.d_head, dtype=gk_t.dtype, device=x.device)
        glb_v = torch.zeros(1, self.n_kv, self.cap + 1, self.d_head, dtype=gv_t.dtype, device=x.device)
        glb_k[:, :, 0:1, :] = m.sink_k.to(gk_t.dtype)
        glb_v[:, :, 0:1, :] = m.sink_v.to(gv_t.dtype)
        glb_k[:, :, 1 : T + 1, :] = gk_t
        glb_v[:, :, 1 : T + 1, :] = gv_t

        k_all = glb_k[:, :, : T + 1, :]
        v_all = glb_v[:, :, : T + 1, :]
        row = torch.arange(T, device=x.device).unsqueeze(1)
        col = torch.arange(T + 1, device=x.device).unsqueeze(0)
        g_mask = torch.where(
            col <= (row + 1),
            torch.zeros(1, device=x.device, dtype=x.dtype),
            torch.full((1,), -1e9, device=x.device, dtype=x.dtype),
        ).unsqueeze(0).unsqueeze(0)
        log_pos = torch.log1p(torch.arange(T, device=x.device, dtype=torch.float32) / 128.0).view(1, 1, T, 1)

        h, b4, b5 = self._prefill_global(m.global_2, h, k_all, v_all, g_mask, log_pos)
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)

        logits = torch.matmul(m.core_norm(h), self.e_eff.T)
        return logits, {
            "rk_s": [rk0, rk1, rk3, rk5],
            "rv_s": [rv0, rv1, rv3, rv5],
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11],
            "fg2_s": fg2_s,
            "offset": T,
        }

    @torch.no_grad()
    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> torch.Tensor:
        m = self.model
        pos = state["offset"]
        x = self.e_eff[tok_id].view(1, 1, self.cfg.d_model)
        rk_s, rv_s, cb = state["rk_s"], state["rv_s"], state["cbuf"]

        h, rk_s[0], rv_s[0], cb[0], cb[1], v0 = self._local_step(m.local_0, x, rk_s[0], rv_s[0], pos, cb[0], cb[1], v0=None)
        h, state["fg2_s"] = m.fg2_branch.step_one(h, state["fg2_s"])
        h, rk_s[1], rv_s[1], cb[2], cb[3], _ = self._local_step(m.local_1, h, rk_s[1], rv_s[1], pos, cb[2], cb[3], v0=v0)

        hn = m.global_kv_norm(h)
        gk = m.global_k_norm(m.global_k_proj(hn).view(1, 1, self.n_kv, self.d_head).transpose(1, 2))
        gv = m.global_v_proj(hn).view(1, 1, self.n_kv, self.d_head).transpose(1, 2)
        lam = torch.sigmoid(m.global_v_res_logit).to(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        state["glb_k"][:, :, pos + 1 : pos + 2, :] = gk
        state["glb_v"][:, :, pos + 1 : pos + 2, :] = gv
        k_all = state["glb_k"][:, :, : pos + 2, :]
        v_all = state["glb_v"][:, :, : pos + 2, :]

        h, cb[4], cb[5] = self._global_step(m.global_2, h, k_all, v_all, pos, cb[4], cb[5])
        h, rk_s[2], rv_s[2], cb[6], cb[7], _ = self._local_step(m.local_3, h, rk_s[2], rv_s[2], pos, cb[6], cb[7], v0=v0)
        h, cb[8], cb[9] = self._global_step(m.global_4, h, k_all, v_all, pos, cb[8], cb[9])
        h, rk_s[3], rv_s[3], cb[10], cb[11], _ = self._local_step(m.local_5, h, rk_s[3], rv_s[3], pos, cb[10], cb[11], v0=v0)

        logits = torch.matmul(m.core_norm(h), self.e_eff.T)[0, 0]
        state["offset"] = pos + 1
        return logits
