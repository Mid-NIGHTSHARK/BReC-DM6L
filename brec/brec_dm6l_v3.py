"""
Milestone 72 — BReC-DM6L-v3 Architecture Lab (brec/brec_dm6l_v3.py):
Two single-variable 2026 upgrades built cleanly on top of locked v2 (M60-B: FG2-GDN2-Neg + Dual-Depth Engram):
  1. CanonVectorizedEngramModule (DeepSeek Engram Tokenizer Compression, arXiv:2601.07372):
     Static NFKC + lowercase + whitespace-strip canonical equivalence projection before 2/3-gram hashing
     (0 extra params, 0 extra KV bytes, higher effective slot density).
  2. ASEntmaxGlobalNoPEBlock (Adaptive-Scalable 1.5-Entmax, ICLR 2026, arXiv:2506.16640):
     Replaces dense softmax in global_2 & global_4 with exact 1.5-entmax (p_i = max(0, (z_i - tau)/2)^2)
     via a zero-sort 15-step bracketed bisection solver + exact 3-line analytic VJP (mx.custom_function),
     assigning exact 0.0 attention weight to irrelevant filler and distractor tokens.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import unicodedata

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.brec_dm6l import make_dm6l_9m_config
from brec.brec_dm6l_m54 import FG2GDN2NegBranch
from brec.brec_dm6l_m56 import VectorizedEngramModule
from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    CanonK4,
    FairGlobalNoPEBlock,
    FairHybridConfig,
    FairLocalSWABlock,
    ReLU2MLP,
    _scatter_ring,
    _tail_buf3,
)
from brec.morphchar import LightweightMTPHead
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def build_canonical_vocab_map(tokenizer: Tokenizer, vocab_size: Optional[int] = None) -> np.ndarray:
    """
    DeepSeek Engram Tokenizer Compression (arXiv:2601.07372):
    Maps raw token IDs onto canonical equivalence IDs via NFKC + lowercase + whitespace strip
    so morphological/whitespace variants ('Python', ' python', 'PYTHON') share N-gram memory slots.
    """
    V = int(vocab_size or tokenizer.get_vocab_size())
    canon_to_id: Dict[str, int] = {}
    lut = np.zeros((V,), dtype=np.uint32)
    for tid in range(V):
        raw = tokenizer.decode([tid], skip_special_tokens=False)
        norm = unicodedata.normalize("NFKC", raw).lower().strip()
        if not norm:
            norm = f"<ws:{raw!r}>"
        cid = canon_to_id.get(norm)
        if cid is None:
            cid = len(canon_to_id)
            canon_to_id[norm] = cid
        lut[tid] = cid
    return lut


@mx.custom_function
def entmax15_last_axis(z: mx.array) -> mx.array:
    """
    Exact 1.5-Entmax along the last axis: p_i = max(0, (z_i - tau) / 2)^2, sum_i p_i = 1.
    Uses a zero-sort 10-step monotone convex Newton solver starting at tau_0 = z_max - 2.0:
      f(tau) = sum_i s_i^2,  f'(tau) = -sum_i s_i  =>  tau <- tau + (f(tau) - 1) / sum_i s_i.
    Guaranteed monotone convergence without overshooting (f is convex & decreasing) to < 1e-6.
    """
    zf = z.astype(mx.float32)
    z_max = mx.max(zf, axis=-1, keepdims=True)
    tau = z_max - 2.0
    for _ in range(10):
        s = mx.maximum(0.5 * (zf - tau), 0.0)
        mass = mx.sum(s * s, axis=-1, keepdims=True)
        s_sum = mx.maximum(mx.sum(s, axis=-1, keepdims=True), 1e-12)
        tau = tau + (mass - 1.0) / s_sum
    s = mx.maximum(0.5 * (zf - tau), 0.0)
    p = s * s
    p = p / mx.maximum(mx.sum(p, axis=-1, keepdims=True), 1e-12)
    return p.astype(z.dtype)


@entmax15_last_axis.vjp
def _entmax15_vjp(primals, cotangent, output):
    """
    Exact analytic Jacobian-vector product for alpha = 1.5 entmax:
      Let s_i = sqrt(p_i) = max(0, (z_i - tau)/2).
      dp_i / dz_j = s_i * delta_{ij} - (s_i * s_j) / sum_k s_k.
      => g_z = s * (g - sum_k(s_k * g_k) / sum_k(s_k)).
    """
    is_tup = isinstance(primals, tuple)
    z = primals[0] if is_tup else primals
    p = output.astype(mx.float32)
    g = cotangent.astype(mx.float32)
    s = mx.sqrt(mx.maximum(p, 0.0))
    s_sum = mx.maximum(mx.sum(s, axis=-1, keepdims=True), 1e-12)
    dot = mx.sum(s * g, axis=-1, keepdims=True) / s_sum
    gz = (s * (g - dot)).astype(z.dtype)
    return (gz,) if is_tup else gz


class CanonVectorizedEngramModule(VectorizedEngramModule):
    """VectorizedEngramModule with DeepSeek canonical token equivalence projection before hashing."""

    def __init__(
        self,
        d_model: int,
        canon_lut_np: np.ndarray,
        d_emb_head: int = 12,
        bigram_sizes=None,
        trigram_sizes=None,
    ):
        super().__init__(d_model, d_emb_head=d_emb_head, bigram_sizes=bigram_sizes, trigram_sizes=trigram_sizes)
        self._canon_lut = mx.array(canon_lut_np.astype(np.uint32), dtype=mx.uint32)

    def forward_with_state(self, h: mx.array, token_ids: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        _, L, _ = h.shape
        u0 = self._canon_lut[token_ids] + self._one_u32
        u_pad = mx.pad(u0, [(0, 0), (2, 0)], constant_values=0)
        u1 = u_pad[:, 1 : 1 + L]
        u2 = u_pad[:, 0:L]
        prev_u = u_pad[:, L : L + 2]

        e_t = self._lookup_vectorized(u0, u1, u2).astype(h.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        dot = mx.sum(self.h_norm(h).astype(mx.float32) * self.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True)
        alpha = mx.sigmoid(dot * self.inv_sqrt_d).astype(h.dtype)
        v_tilde = alpha * v_e

        vn = self.v_norm(v_tilde)
        conv_buf = _tail_buf3(vn)
        w = self.engram_conv_w.astype(h.dtype)
        xp = mx.pad(vn, [(0, 0), (3, 0), (0, 0)])
        conv = (
            xp[:, 3 : 3 + L, :] * w[0]
            + xp[:, 2 : 2 + L, :] * w[1]
            + xp[:, 1 : 1 + L, :] * w[2]
            + xp[:, 0:L, :] * w[3]
        )
        return h + v_tilde + nn.silu(conv), prev_u, conv_buf

    def step_one(self, h_t: mx.array, tok_id: mx.array, prev_u: mx.array, conv_buf: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        u0 = self._canon_lut[tok_id] + self._one_u32
        u1 = prev_u[:, 1:2]
        u2 = prev_u[:, 0:1]
        new_prev_u = mx.concatenate([u1, u0], axis=1)

        e_t = self._lookup_vectorized(u0, u1, u2).astype(h_t.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        dot = mx.sum(self.h_norm(h_t).astype(mx.float32) * self.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True)
        alpha = mx.sigmoid(dot * self.inv_sqrt_d).astype(h_t.dtype)
        v_tilde = alpha * v_e

        vn = self.v_norm(v_tilde)
        w = self.engram_conv_w.astype(h_t.dtype)
        conv = (
            vn * w[0]
            + conv_buf[:, 2:3, :] * w[1]
            + conv_buf[:, 1:2, :] * w[2]
            + conv_buf[:, 0:1, :] * w[3]
        )
        new_conv_buf = mx.concatenate([conv_buf[:, 1:3, :], vn], axis=1)
        return h_t + v_tilde + nn.silu(conv), new_prev_u, new_conv_buf


class ASEntmaxGlobalNoPEBlock(nn.Module):
    """
    Global-NoPE block with Adaptive-Scalable 1.5-Entmax (ICLR 2026, arXiv:2506.16640):
    Scales attention logits by (1 + softplus(ssmax_s) * log1p(pos/128)) and applies exact 1.5-entmax,
    assigning exact 0.0 probability to irrelevant filler/distractor tokens while attending to Shared Depth-2 KV.
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = nn.RMSNorm(d_model)
        self.canon_a = CanonK4(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        # Slightly higher init (-1.1 -> softplus ~ 0.287) calibrated for 1.5-entmax scale
        self.ssmax_s = mx.full((1, n_heads, 1, 1), -1.1, dtype=mx.float32)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.canon_c = CanonK4(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)

    def _gqa_attend_entmax15(self, q: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array) -> mx.array:
        B, H, Lq, D = q.shape
        n_kv = k_all.shape[1]
        Lk = k_all.shape[2]
        rep = H // n_kv
        if rep > 1:
            k_exp = mx.broadcast_to(k_all[:, :, None, :, :], (B, n_kv, rep, Lk, D)).reshape(B, H, Lk, D)
            v_exp = mx.broadcast_to(v_all[:, :, None, :, :], (B, n_kv, rep, Lk, D)).reshape(B, H, Lk, D)
        else:
            k_exp, v_exp = k_all, v_all

        scores = (q.astype(mx.float32) @ k_exp.swapaxes(-1, -2).astype(mx.float32)) * self.scale
        scores = scores + g_mask.astype(mx.float32)
        probs = entmax15_last_axis(scores)
        out = probs @ v_exp.astype(mx.float32)
        return out.astype(q.dtype)

    def __call__(self, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array) -> mx.array:
        B, L, D = x.shape
        h = self.canon_a(self.norm1(x))
        q = self.q_norm(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(self.ssmax_s) * log_pos).astype(q.dtype)
        out = self._gqa_attend_entmax15(q, k_all, v_all, g_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return x


class BReCDM6LV3Model(nn.Module):
    """
    BReC-DM6L-v3 Lab Model (built on locked M60-B: FG2-GDN2-Neg + Dual-Depth Engram):
      - use_canon_engram: DeepSeek canonical token equivalence projection before Engram hashing
      - use_asentmax: Adaptive-Scalable 1.5-Entmax in global_2 and global_4
    """

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        canon_lut_np: Optional[np.ndarray] = None,
        use_canon_engram: bool = False,
        use_asentmax: bool = False,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        engram_d_emb_head: int = 24,
        z_loss_weight: float = 1e-4,
    ):
        super().__init__()
        self.cfg = cfg
        self.use_canon_engram = bool(use_canon_engram)
        self.use_asentmax = bool(use_asentmax)
        self.z_loss_weight = float(z_loss_weight)
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)
        d_head = cfg.d_model // cfg.n_heads

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha_logit = mx.zeros((1,), dtype=mx.float32)

        self.local_0 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        self.fg2_branch = FG2GDN2NegBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)
        self.local_1 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)
        self.sink_k = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)
        self.sink_v = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)

        GlobalCls = ASEntmaxGlobalNoPEBlock if self.use_asentmax else FairGlobalNoPEBlock
        self.global_2 = GlobalCls(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.global_4 = GlobalCls(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)

        assert engram_d_emb_head % 2 == 0
        half_d = engram_d_emb_head // 2
        if self.use_canon_engram:
            assert canon_lut_np is not None and len(canon_lut_np) == cfg.vocab_size
            self.engram_g2 = CanonVectorizedEngramModule(cfg.d_model, canon_lut_np, d_emb_head=half_d)
            self.engram_g4 = CanonVectorizedEngramModule(cfg.d_model, canon_lut_np, d_emb_head=half_d)
        else:
            self.engram_g2 = VectorizedEngramModule(cfg.d_model, d_emb_head=half_d)
            self.engram_g4 = VectorizedEngramModule(cfg.d_model, d_emb_head=half_d)

        self.local_3 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.local_5 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]
        assert_no_zero_dim_params(self)

    def effective_char_alpha(self) -> mx.array:
        return 2.0 * mx.sigmoid(self.char_alpha_logit.astype(mx.float32))

    def compute_effective_embeddings(self) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.effective_char_alpha().astype(c.dtype)
        return e_id + e_char

    def _build_global_kv_nope(self, h: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3))
        gv = self.global_v_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
        h = self.fg2_branch(h)
        h = self.local_1(h, swa_mask=swa_mask, v0=v0)

        gk, gv = self._build_global_kv_nope(h, v0)
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        sk = mx.broadcast_to(self.sink_k.astype(gk.dtype), (B, n_kv, 1, dh))
        sv = mx.broadcast_to(self.sink_v.astype(gv.dtype), (B, n_kv, 1, dh))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h = self.global_2(h, k_all, v_all, g_mask, log_pos)
        h = self.engram_g2(h, token_ids)
        h = self.local_3(h, swa_mask=swa_mask, v0=v0)
        h = self.global_4(h, k_all, v_all, g_mask, log_pos)
        h = self.engram_g4(h, token_ids)
        h = self.local_5(h, swa_mask=swa_mask, v0=v0)
        return self.core_norm(h), e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: bool = False) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(token_ids, use_checkpoint=use_checkpoint)
        targets = token_ids[:, 1:]
        ntp_logits = h[:, :-1, :] @ e_eff.T
        ce_ntp = nn.losses.cross_entropy(ntp_logits, targets, reduction="none").astype(mx.float32)
        nll_sum = mx.sum(ce_ntp)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        if include_mtp and self.z_loss_weight > 0.0:
            lse = mx.logsumexp(ntp_logits, axis=-1).astype(mx.float32)
            total_loss = total_loss + self.z_loss_weight * mx.mean(lse * lse)

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    h_k = head(h[:, :-shift, :])
                    ce_k = nn.losses.cross_entropy(h_k @ e_eff.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k
        return total_loss, exact_bpb, n_bytes

    def ssmax_mean(self) -> float:
        vals = [
            mx.mean(nn.softplus(self.global_2.ssmax_s.astype(mx.float32))),
            mx.mean(nn.softplus(self.global_4.ssmax_s.astype(mx.float32))),
        ]
        m = mx.mean(mx.stack(vals))
        mx.eval(m)
        return float(m.item())

    def diagnostic_metrics(self) -> Dict[str, float]:
        bk = mx.mean(2.0 * mx.sigmoid(self.fg2_branch.fg2_gate_bk.bias.astype(mx.float32)))
        bv = mx.mean(mx.sigmoid(self.fg2_branch.fg2_gate_bv.bias.astype(mx.float32)))
        wv2 = mx.sqrt(mx.mean(self.engram_g2.w_v.weight.astype(mx.float32) ** 2))
        wv4 = mx.sqrt(mx.mean(self.engram_g4.w_v.weight.astype(mx.float32) ** 2))
        mx.eval(bk, bv, wv2, wv4)
        return {
            "gdn2_bk": round(float(bk.item()), 4),
            "gdn2_bv": round(float(bv.item()), 4),
            "eng2_wv_rms": round(float(wv2.item()), 4),
            "eng4_wv_rms": round(float(wv4.item()), 4),
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        return {"total": total}


class StaticBReCDM6LV3Engine:
    """Compiled sync-free Metal static-KV/ring/Canon/GDN2/CanonEngram/ASEntmax decode engine."""

    def __init__(self, model: BReCDM6LV3Model, global_cap: int = 4096):
        self.model = model
        self.cfg = model.cfg
        self.W = int(model.cfg.swa_window)
        self.cap = int(global_cap)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        half = self.d_head // 2
        self._inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / self.d_head)))
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap + 1, dtype=mx.int32)
        self._compile_kernel()

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        w_idx = self._w_idx
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model
        use_entmax = m.use_asentmax

        def _local_step(block: FairLocalSWABlock, x, rk, rv, pos_arr, b_ca, b_cc, v0=None):
            h_n1 = block.norm1(x)
            h, n_ca = block.canon_a.step_one(h_n1, b_ca)
            q = block.q_norm(block.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3))
            k = block.k_norm(block.k_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3))
            v = block.v_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
            q = _apply_rope_pos(q, pos_arr, inv_freq)
            k = _apply_rope_pos(k, pos_arr, inv_freq)
            v_raw = v
            if block.use_v_res and v0 is not None:
                lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
                v = (1.0 - lam) * v + lam * v0

            slot = pos_arr % W
            is_s = (w_idx == slot)[None, None, :, None]
            new_rk = mx.where(is_s, k, rk)
            new_rv = mx.where(is_s, v, rv)
            zero = mx.array(0.0, dtype=x.dtype)
            neg = mx.array(-1e9, dtype=x.dtype)
            valid = (pos_arr >= W) | (w_idx <= pos_arr)
            s_mask = mx.where(valid, zero, neg)[None, None, None, :]
            out = mx.fast.scaled_dot_product_attention(q, new_rk, new_rv, scale=block.scale, mask=s_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            x = x + block.ffn(hc)
            return x, new_rk, new_rv, n_ca, n_cc, v_raw

        def _global_step(block, x, glb_k, glb_v, g_mask, pos_arr, b_ca, b_cc):
            h_n1 = block.norm1(x)
            h, n_ca = block.canon_a.step_one(h_n1, b_ca)
            q = block.q_norm(block.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3))
            log_p = mx.log1p(pos_arr.astype(mx.float32) / 128.0)
            q = q * (1.0 + nn.softplus(block.ssmax_s) * log_p).astype(q.dtype)
            if use_entmax:
                out = block._gqa_attend_entmax15(q, glb_k, glb_v, g_mask)
            else:
                out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=block.scale, mask=g_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            x = x + block.ffn(hc)
            return x, n_ca, n_cc

        def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, eng_u2, eng_cb2, eng_u4, eng_cb4):
            x = e_eff[tok_id]
            h, rk0, rv0, b0, b1, v0 = _local_step(m.local_0, x, rk_s[0], rv_s[0], pos_arr, cbuf[0], cbuf[1], v0=None)
            h, fg2_s = m.fg2_branch.step_one(h, fg2_s)
            h, rk1, rv1, b2, b3, _ = _local_step(m.local_1, h, rk_s[1], rv_s[1], pos_arr, cbuf[2], cbuf[3], v0=v0)

            hn = m.global_kv_norm(h)
            gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3))
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
            lam = mx.sigmoid(m.global_v_res_logit).astype(gv.dtype)
            gv = (1.0 - lam) * gv + lam * v0
            slot_pos = pos_arr + 1
            is_g = (g_idx == slot_pos)[None, None, :, None]
            glb_k = mx.where(is_g, gk, glb_k)
            glb_v = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=x.dtype)
            neg = mx.array(-1e9, dtype=x.dtype)
            g_mask = mx.where(g_idx <= slot_pos, zero, neg)[None, None, None, :]

            h, b4, b5 = _global_step(m.global_2, h, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h, eng_u2, eng_cb2 = m.engram_g2.step_one(h, tok_id, eng_u2, eng_cb2)
            h, rk3, rv3, b6, b7, _ = _local_step(m.local_3, h, rk_s[2], rv_s[2], pos_arr, cbuf[6], cbuf[7], v0=v0)
            h, b8, b9 = _global_step(m.global_4, h, glb_k, glb_v, g_mask, pos_arr, cbuf[8], cbuf[9])
            h, eng_u4, eng_cb4 = m.engram_g4.step_one(h, tok_id, eng_u4, eng_cb4)
            h, rk5, rv5, b10, b11, _ = _local_step(m.local_5, h, rk_s[3], rv_s[3], pos_arr, cbuf[10], cbuf[11], v0=v0)

            logits = (m.core_norm(h) @ e_eff.T)[0, 0]
            new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
            new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, eng_u2, eng_cb2, eng_u4, eng_cb4

        self.c_step = mx.compile(step_fn)

    def _prefill_local(self, block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = _scatter_ring(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    def _prefill_global(self, block, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
        if self.model.use_asentmax:
            out = block._gqa_attend_entmax15(q, k_all, v_all, g_mask)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

    def prefill(self, token_ids: mx.array, n_loops: int = 1) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)

        h, rk0, rv0, b0, b1, v0 = self._prefill_local(m.local_0, x, swa_mask, v0=None)
        h, fg2_s = m.fg2_branch.forward_with_state(h)
        h, rk1, rv1, b2, b3, _ = self._prefill_local(m.local_1, h, swa_mask, v0=v0)

        gk_t, gv_t = m._build_global_kv_nope(h, v0)
        glb_k = mx.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gv_t.dtype)
        glb_k[:, :, 0:1, :] = m.sink_k.astype(gk_t.dtype)
        glb_v[:, :, 0:1, :] = m.sink_v.astype(gv_t.dtype)
        glb_k[:, :, 1 : T + 1, :] = gk_t
        glb_v[:, :, 1 : T + 1, :] = gv_t

        k_all = glb_k[:, :, : T + 1, :]
        v_all = glb_v[:, :, : T + 1, :]
        row = mx.arange(T, dtype=mx.int32)[:, None]
        col = mx.arange(T + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(T, dtype=mx.float32)[None, None, :, None] / 128.0)

        h, b4, b5 = self._prefill_global(m.global_2, h, k_all, v_all, g_mask, log_pos)
        h, eng_u2, eng_cb2 = m.engram_g2.forward_with_state(h, token_ids)
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        h, eng_u4, eng_cb4 = m.engram_g4.forward_with_state(h, token_ids)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)

        logits = m.core_norm(h) @ self.e_eff.T
        return logits, {
            "rk_s": mx.stack([rk0, rk1, rk3, rk5], axis=0),
            "rv_s": mx.stack([rv0, rv1, rv3, rv5], axis=0),
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0),
            "fg2_s": fg2_s,
            "eng_u2": eng_u2,
            "eng_cb2": eng_cb2,
            "eng_u4": eng_u4,
            "eng_cb4": eng_cb4,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        (
            logits,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["eng_u2"],
            state["eng_cb2"],
            state["eng_u4"],
            state["eng_cb4"],
        ) = self.c_step(
            tok_arr,
            pos_arr,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["eng_u2"],
            state["eng_cb2"],
            state["eng_u4"],
            state["eng_cb4"],
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        engram_bytes = 2 * (3 * self.cfg.d_model * 2 + 8)
        return round((kv_bytes + canon_bytes + fg2_bytes + engram_bytes) / 1024.0, 2)


def build_m72_v3_model(
    job_key: str,
    seq_len: int,
    vocab_bytes_np: np.ndarray,
    canon_lut_np: Optional[np.ndarray] = None,
) -> Tuple[BReCDM6LV3Model, FairHybridConfig]:
    cfg = make_dm6l_9m_config(seq_len=seq_len)
    cfg.use_checkpoint = False
    if job_key == "v3_canon_engram":
        cfg.name = "brec-dm6l-v3-canon-engram-14m"
        return BReCDM6LV3Model(cfg, vocab_bytes_np, canon_lut_np=canon_lut_np, use_canon_engram=True, use_asentmax=False, z_loss_weight=0.0), cfg
    if job_key == "v3_asentmax":
        cfg.name = "brec-dm6l-v3-asentmax-14m"
        return BReCDM6LV3Model(cfg, vocab_bytes_np, canon_lut_np=canon_lut_np, use_canon_engram=False, use_asentmax=True, z_loss_weight=0.0), cfg
    raise ValueError(f"Unknown M72 job_key: {job_key}")
