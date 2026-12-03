"""
Milestone 54 — BReC-DM6L-v2 Component Shootout (brec/brec_dm6l_m54.py):
Clean single-variable A/B implementations on top of the locked 6-layer BReC-DM6L-9M blueprint:
  1. M54-A (`dm6l_v2_dar`):    Delta Attention Residuals (additive softmax routing over per-sublayer deltas,
                               replacing fixed V0 residual mixing; 0 extra KV bytes).
  2. M54-B (`dm6l_v2_gdn2`):   FG2-GDN2-Neg (decoupled channel-wise erase b_t in (0,2) enabling negative
                               eigenvalues + channel-wise write w_t in (0,1), scalar decay, exact C=32
                               block-doubling WY triangular inversion; 0 extra state bytes).
  3. M54-C (`dm6l_v2_engram`): Engram-Lite (d_ffn=768 -25% dense FFN compute + O(1) 2/3-gram multi-head
                               hashed conditional memory with context-aware gating & causal DWConv4
                               placed after local_0; +2.26 KB fixed O(1) state, 0 per-token KV growth).
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.brec_dm6l import make_dm6l_9m_config
from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    FairGlobalNoPEBlock,
    FairHybridConfig,
    FairLocalSWABlock,
    _scatter_ring,
    _tail_buf3,
)
from brec.morphchar import LightweightMTPHead
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import DecoupledFG2DeltaBranchV14


def _invert_unit_lower_tri(A: mx.array) -> mx.array:
    """
    Exact 5-level block-doubling inverse T = (I + A)^{-1} for strictly lower-triangular A of shape (..., C, C),
    where C is a power of 2 (e.g. 32). Unlike a truncated Neumann series, every intermediate matrix is an exact
    sub-block inverse, preventing FP32 catastrophic cancellation when negative-eigenvalue erase gates b_t > 1.0.
    """
    *prefix, C, C2 = A.shape
    assert C == C2 and (C & (C - 1)) == 0, f"Chunk size must be power of 2, got {C}"
    T = mx.ones((*prefix, C, 1, 1), dtype=mx.float32)
    s = 1
    while s < C:
        n_blk = C // (2 * s)
        T_pair = T.reshape(*prefix, n_blk, 2, s, s)
        T00 = T_pair[..., 0, :, :]
        T11 = T_pair[..., 1, :, :]
        L10 = mx.stack(
            [
                A[..., (2 * k + 1) * s : (2 * k + 2) * s, (2 * k) * s : (2 * k + 1) * s]
                for k in range(n_blk)
            ],
            axis=-3,
        )
        T10 = -mx.matmul(T11, mx.matmul(L10, T00))
        Z01 = mx.zeros_like(T00)
        top = mx.concatenate([T00, Z01], axis=-1)
        bot = mx.concatenate([T10, T11], axis=-1)
        T = mx.concatenate([top, bot], axis=-2)
        s *= 2
    return T.squeeze(-3)


class DeltaAttnResRouter(nn.Module):
    """
    Additive Delta Attention Residual router over prior near-orthogonal sublayer deltas:
      alpha = softmax_i(w_l . RMSNorm(v_i)),   h_in = h + g_l * sum_i alpha_i * v_i
    All params are 1-D (routed to AdamNoWD automatically by amp_trainer_v2).
    """

    def __init__(self, d_model: int, init_scale: float = 0.1):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.query = mx.zeros((d_model,), dtype=mx.float32)
        self.gate_scale = mx.full((1,), float(init_scale), dtype=mx.float32)

    def __call__(self, h: mx.array, deltas_stack: mx.array) -> mx.array:
        # deltas_stack: [N, B, L, D]
        k = self.norm(deltas_stack)
        logits = mx.sum(k.astype(mx.float32) * self.query[None, None, None, :], axis=-1)
        alpha = mx.softmax(logits, axis=0).astype(h.dtype)
        routed = mx.sum(alpha[..., None] * deltas_stack, axis=0)
        return h + self.gate_scale.astype(h.dtype) * routed


class FG2GDN2NegBranch(nn.Module):
    """
    Gated DeltaNet-2 + Negative Eigenvalues (M54-B):
      - Keeps SCALAR per-head decay alpha_t = sigmoid(fg2_gate_alpha(h)) in (0, 1) (avoids M40 KDA SSMax starvation).
      - Channel-wise key erase gate b_t = 2 * sigmoid(fg2_gate_bk(h)) in (0, 2)^D -> eigenvalues in (-1, 1).
      - Channel-wise value write gate w_t = sigmoid(fg2_gate_bv(h)) in (0, 1)^D.
      - Exact C=32 chunkwise WY recurrence using block-doubling triangular inversion + O(1) step_one parity.
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        hd = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, hd, bias=False)
        self.k_proj = nn.Linear(d_model, hd, bias=False)
        self.v_proj = nn.Linear(d_model, hd, bias=False)

        # Prefix "fg2_gate_" routes weights -> AdamWD and biases -> AdamNoWD in amp_trainer_v2
        self.fg2_gate_alpha = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_alpha.bias = mx.full((n_heads,), 2.0, dtype=mx.float32)

        self.fg2_gate_bk = nn.Linear(d_model, hd, bias=True)
        self.fg2_gate_bk.bias = mx.full((hd,), -0.5, dtype=mx.float32)  # 2*sigmoid(-0.5) ~= 0.755 initial erase

        self.fg2_gate_bv = nn.Linear(d_model, hd, bias=True)
        self.fg2_gate_bv.bias = mx.full((hd,), -1.0, dtype=mx.float32)  # sigmoid(-1.0) ~= 0.269 initial write

        self.out_norm = nn.RMSNorm(hd)
        self.o_proj = nn.Linear(hd, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, hd), dtype=mx.float32)

        idx = mx.arange(chunk_size, dtype=mx.int32)
        self._strict_lower = (idx[:, None] > idx[None, :])
        self._causal_lower = (idx[:, None] >= idx[None, :])

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).transpose(0, 2, 1).astype(mx.float32))
        beta_k = 2.0 * mx.sigmoid(self.fg2_gate_bk(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, alpha, beta_k, beta_v

    def forward_with_state(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v = self._project_inputs(x)
        e = beta_k * k
        z = beta_v * v

        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
            e = mx.pad(e, [(0, 0), (0, 0), (0, pad), (0, 0)])
            z = mx.pad(z, [(0, 0), (0, 0), (0, pad), (0, 0)])
            alpha = mx.pad(alpha, [(0, 0), (0, 0), (0, pad)], constant_values=1.0)

        L_pad = L + pad
        N = L_pad // C
        H, D = self.n_heads, self.d_head
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        e = e.reshape(B, H, N, C, D)
        z = z.reshape(B, H, N, C, D)
        alpha = alpha.reshape(B, H, N, C)

        log_a = mx.log(mx.maximum(alpha, 1e-4))
        g = mx.cumsum(log_a, axis=-1)
        gamma = mx.exp(g)
        g_diff = g[..., :, None] - g[..., None, :]
        Gamma_strict = mx.where(self._strict_lower, mx.exp(mx.where(self._strict_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)
        Gamma_causal = mx.where(self._causal_lower, mx.exp(mx.where(self._causal_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)

        ek = mx.matmul(e, k.swapaxes(-1, -2))
        A = Gamma_strict * ek
        T = _invert_unit_lower_tri(A)

        W = mx.matmul(T, gamma[..., None] * e)
        U = mx.matmul(T, z)
        qk_g = mx.matmul(q, k.swapaxes(-1, -2)) * Gamma_causal

        g_end = g[..., -1:]
        gamma_end = mx.exp(g_end)[..., None]
        k_decay = k * mx.exp(mx.minimum(g_end - g, 0.0))[..., None]

        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - mx.matmul(W[:, :, c], S.swapaxes(-1, -2))
            o_c = mx.matmul(q[:, :, c] * gamma[:, :, c, :, None], S.swapaxes(-1, -2)) + mx.matmul(qk_g[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = gamma_end[:, :, c] * S + mx.matmul(u_tilde.swapaxes(-1, -2), k_decay[:, :, c])

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype))), S

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_state(x)[0]

    def step_one(self, x_t: mx.array, S: mx.array) -> Tuple[mx.array, mx.array]:
        """Exact O(1) single-token recurrent update: x_t (1,1,D), S (1,H,d,d) FP32 -> (y_t, S_new)."""
        H, D = self.n_heads, self.d_head
        h = self.norm(x_t)
        q = self.q_proj(h).reshape(1, H, D).astype(mx.float32)
        k = self.k_proj(h).reshape(1, H, D).astype(mx.float32)
        v = self.v_proj(h).reshape(1, H, D).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).reshape(1, H, 1, 1).astype(mx.float32))
        beta_k = 2.0 * mx.sigmoid(self.fg2_gate_bk(h).reshape(1, H, D).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(1, H, D).astype(mx.float32))

        e = beta_k * k
        z = beta_v * v
        se = mx.sum(S * e[:, :, None, :], axis=-1)
        u_t = z - alpha[..., 0] * se
        S_new = alpha * S + u_t[:, :, :, None] * k[:, :, None, :]
        o_t = mx.sum(S_new * q[:, :, None, :], axis=-1).reshape(1, 1, H * D)
        y_t = x_t + self.o_proj(self.out_norm(o_t.astype(x_t.dtype)))
        return y_t, S_new


class EngramLiteModule(nn.Module):
    """
    DeepSeek-style O(1) Conditional N-Gram Memory (M54-C):
      - 4 hashed bigram tables + 4 hashed trigram tables (distinct prime sizes, d_emb_head=24 -> d_engram=192).
      - All table weights named `engram_emb_tables` (containing "emb") so amp_trainer_v2 routes 100% to AdamWD.
      - Context-aware scalar gate: alpha = sigmoid(<RMSNorm(h), RMSNorm(W_K e)> / sqrt(d_model)).
      - Fused residual + SiLU(causal DWConv4(RMSNorm(alpha * W_V e))) with exact O(1) StaticEngine state.
    """

    BIGRAM_PRIMES = (16381, 16369, 16363, 16349)
    TRIGRAM_PRIMES = (32749, 32719, 32717, 32713)

    _P0 = (15485863, 32452843, 49979687, 67867967)
    _P1 = (86028121, 104395301, 122949823, 141650939)
    _Q0 = (160481183, 179424673, 198491317, 217645177)
    _Q1 = (236887691, 256203161, 275604541, 295075147)
    _Q2 = (314606869, 334214459, 353868013, 373587883)

    def __init__(self, d_model: int, d_emb_head: int = 24, bigram_sizes=None, trigram_sizes=None):
        super().__init__()
        self.d_model = d_model
        self.d_emb_head = d_emb_head
        self.bigram_sizes = tuple(bigram_sizes or self.BIGRAM_PRIMES)
        self.trigram_sizes = tuple(trigram_sizes or self.TRIGRAM_PRIMES)
        n_tables = len(self.bigram_sizes) + len(self.trigram_sizes)
        self.d_engram = n_tables * d_emb_head

        tables = []
        for sz in self.bigram_sizes + self.trigram_sizes:
            emb = nn.Embedding(sz, d_emb_head)
            emb.weight = mx.random.normal((sz, d_emb_head)) * 0.02
            tables.append(emb)
        self.engram_emb_tables = tables

        self.w_k = nn.Linear(self.d_engram, d_model, bias=False)
        self.w_v = nn.Linear(self.d_engram, d_model, bias=False)
        self.w_v.weight = self.w_v.weight * 0.05  # Gentle non-zero init -> live grads on step 0 without perturbing L0

        self.h_norm = nn.RMSNorm(d_model)
        self.k_norm = nn.RMSNorm(d_model)
        self.v_norm = nn.RMSNorm(d_model)
        self.engram_conv_w = mx.zeros((4, d_model), dtype=mx.float32)  # "conv" -> AdamWD
        self.inv_sqrt_d = float(d_model) ** -0.5

        self._p0 = [mx.array(v, dtype=mx.uint32) for v in self._P0[: len(self.bigram_sizes)]]
        self._p1 = [mx.array(v, dtype=mx.uint32) for v in self._P1[: len(self.bigram_sizes)]]
        self._m2 = [mx.array(v, dtype=mx.uint32) for v in self.bigram_sizes]

        self._q0 = [mx.array(v, dtype=mx.uint32) for v in self._Q0[: len(self.trigram_sizes)]]
        self._q1 = [mx.array(v, dtype=mx.uint32) for v in self._Q1[: len(self.trigram_sizes)]]
        self._q2 = [mx.array(v, dtype=mx.uint32) for v in self._Q2[: len(self.trigram_sizes)]]
        self._m3 = [mx.array(v, dtype=mx.uint32) for v in self.trigram_sizes]
        self._one_u32 = mx.array(1, dtype=mx.uint32)

    def _lookup_ngrams(self, u0: mx.array, u1: mx.array, u2: mx.array) -> mx.array:
        parts = []
        n2 = len(self.bigram_sizes)
        for i in range(n2):
            idx = mx.bitwise_xor(u0 * self._p0[i], u1 * self._p1[i]) % self._m2[i]
            parts.append(self.engram_emb_tables[i](idx.astype(mx.int32)))
        for j in range(len(self.trigram_sizes)):
            h1 = mx.bitwise_xor(u0 * self._q0[j], u1 * self._q1[j])
            idx = mx.bitwise_xor(h1, u2 * self._q2[j]) % self._m3[j]
            parts.append(self.engram_emb_tables[n2 + j](idx.astype(mx.int32)))
        return mx.concatenate(parts, axis=-1)

    def forward_with_state(self, h: mx.array, token_ids: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        _, L, _ = h.shape
        u0 = token_ids.astype(mx.uint32) + self._one_u32
        u_pad = mx.pad(u0, [(0, 0), (2, 0)], constant_values=0)
        u1 = u_pad[:, 1 : 1 + L]
        u2 = u_pad[:, 0:L]
        prev_u = u_pad[:, L : L + 2]  # [B, 2] = [u_{L-2}, u_{L-1}]

        e_t = self._lookup_ngrams(u0, u1, u2).astype(h.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        gate_logit = mx.sum(self.h_norm(h).astype(mx.float32) * self.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True) * self.inv_sqrt_d
        alpha = mx.sigmoid(gate_logit).astype(h.dtype)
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

    def __call__(self, h: mx.array, token_ids: mx.array) -> mx.array:
        return self.forward_with_state(h, token_ids)[0]

    def step_one(self, h_t: mx.array, tok_id: mx.array, prev_u: mx.array, conv_buf: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        u0 = tok_id.astype(mx.uint32) + self._one_u32  # (1, 1)
        u1 = prev_u[:, 1:2]
        u2 = prev_u[:, 0:1]
        new_prev_u = mx.concatenate([u1, u0], axis=1)

        e_t = self._lookup_ngrams(u0, u1, u2).astype(h_t.dtype)
        k_e = self.w_k(e_t)
        v_e = self.w_v(e_t)
        gate_logit = mx.sum(self.h_norm(h_t).astype(mx.float32) * self.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True) * self.inv_sqrt_d
        alpha = mx.sigmoid(gate_logit).astype(h_t.dtype)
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


def _local_attn_delta(block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None, return_v: bool = False):
    B, L, D = x.shape
    h = block.canon_a(block.norm1(x))
    q = block.rope(block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
    k = block.rope(block.k_norm(block.k_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
    v = block.v_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
    v_raw = v
    if block.use_v_res and v0 is not None:
        lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    delta = block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, L, D))
    return (delta, v_raw) if return_v else delta


def _global_attn_delta(block: FairGlobalNoPEBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array) -> mx.array:
    B, L, D = x.shape
    h = block.canon_a(block.norm1(x))
    q = block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
    q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
    out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    return block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, L, D))


def _block_ffn_delta(block, x: mx.array) -> mx.array:
    return block.ffn(block.canon_c(block.norm2(x)))


class BReCDM6LM54Model(nn.Module):
    """6-Layer Untied Dual-Memory Hybrid with M54 component flags (DAR / GDN2-Neg / Engram-Lite)."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        use_delta_attnres: bool = False,
        use_gdn2_neg: bool = False,
        use_engram_lite: bool = False,
        engram_bigram_sizes=None,
        engram_trigram_sizes=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.use_delta_attnres = bool(use_delta_attnres)
        self.use_gdn2_neg = bool(use_gdn2_neg)
        self.use_engram_lite = bool(use_engram_lite)

        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)
        d_head = cfg.d_model // cfg.n_heads

        # 16B Compositional CharHead-8k
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.ones((1,), dtype=mx.float32)

        # Pure swap: disable V0 mixing when testing Delta-AttnRes
        v_res_on = not self.use_delta_attnres

        self.local_0 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        if self.use_engram_lite:
            self.engram = EngramLiteModule(
                cfg.d_model,
                d_emb_head=24,
                bigram_sizes=engram_bigram_sizes,
                trigram_sizes=engram_trigram_sizes,
            )

        if self.use_gdn2_neg:
            self.fg2_branch = FG2GDN2NegBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)
        else:
            self.fg2_branch = DecoupledFG2DeltaBranchV14(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)

        self.local_1 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=v_res_on)

        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        if v_res_on:
            self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)
        self.sink_k = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)
        self.sink_v = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)

        self.global_2 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.local_3 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=v_res_on)
        self.global_4 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.local_5 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=v_res_on)

        if self.use_delta_attnres:
            # 12 routers (every sublayer entry from local_0.ffn through local_5.ffn, including fg2_branch)
            self.dar_routers = [DeltaAttnResRouter(cfg.d_model, init_scale=0.1) for _ in range(12)]

        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]
        assert_no_zero_dim_params(self)

    def compute_effective_embeddings(self) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.char_alpha.astype(c.dtype)
        return e_id + e_char

    def _build_global_kv_nope(self, h: mx.array, v0: Optional[mx.array]) -> Tuple[mx.array, mx.array]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3))
        gv = self.global_v_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3)
        if (not self.use_delta_attnres) and (v0 is not None):
            lam = mx.sigmoid(self.global_v_res_logit).astype(gv.dtype)
            gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def _ckpt_fg2(self, h: mx.array) -> mx.array:
        def _inner(p, h_i):
            self.fg2_branch.update(p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

    def _ckpt_pair_std(self, g_block, l_block, h, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            l_block.update(lp)
            h_g = g_block(h_i, ka, va, gm, lpos)
            return l_block(h_g, swa_mask=sm, v0=v0_i)
        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(),
            l_block.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def _run_pair_dar(self, g_block, l_block, r_idx: int, h: mx.array, d_stack: mx.array, k_all, v_all, g_mask, log_pos, swa_mask):
        r0, r1, r2, r3 = self.dar_routers[r_idx], self.dar_routers[r_idx + 1], self.dar_routers[r_idx + 2], self.dar_routers[r_idx + 3]
        d_ga = _global_attn_delta(g_block, r0(h, d_stack), k_all, v_all, g_mask, log_pos)
        h = h + d_ga
        d_stack = mx.concatenate([d_stack, d_ga[None]], axis=0)

        d_gf = _block_ffn_delta(g_block, r1(h, d_stack))
        h = h + d_gf
        d_stack = mx.concatenate([d_stack, d_gf[None]], axis=0)

        d_la = _local_attn_delta(l_block, r2(h, d_stack), swa_mask, v0=None)
        h = h + d_la
        d_stack = mx.concatenate([d_stack, d_la[None]], axis=0)

        d_lf = _block_ffn_delta(l_block, r3(h, d_stack))
        h = h + d_lf
        d_stack = mx.concatenate([d_stack, d_lf[None]], axis=0)
        return h, d_stack

    def _ckpt_pair_dar(self, g_block, l_block, r_idx: int, h: mx.array, d_stack: mx.array, k_all, v_all, g_mask, log_pos, swa_mask):
        r0, r1, r2, r3 = self.dar_routers[r_idx], self.dar_routers[r_idx + 1], self.dar_routers[r_idx + 2], self.dar_routers[r_idx + 3]

        def _inner(gp, lp, p0, p1, p2, p3, h_i, ds_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            l_block.update(lp)
            r0.update(p0)
            r1.update(p1)
            r2.update(p2)
            r3.update(p3)
            return self._run_pair_dar(g_block, l_block, r_idx, h_i, ds_i, ka, va, gm, lpos, sm)

        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(),
            l_block.trainable_parameters(),
            r0.trainable_parameters(),
            r1.trainable_parameters(),
            r2.trainable_parameters(),
            r3.trainable_parameters(),
            h, d_stack, k_all, v_all, g_mask, log_pos, swa_mask,
        )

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

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)

        if not self.use_delta_attnres:
            h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
            if self.use_engram_lite:
                h = self.engram(h, token_ids)
            h = self._ckpt_fg2(h) if do_ckpt else self.fg2_branch(h)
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

            if do_ckpt:
                h = self._ckpt_pair_std(self.global_2, self.local_3, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
                h = self._ckpt_pair_std(self.global_4, self.local_5, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.local_3(self.global_2(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
                h = self.local_5(self.global_4(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
            return self.core_norm(h), e_eff

        # Delta-AttnRes path (pure swap for V0)
        d_stack = x[None]
        d_a0 = _local_attn_delta(self.local_0, x, swa_mask, v0=None)
        h = x + d_a0
        d_stack = mx.concatenate([d_stack, d_a0[None]], axis=0)

        d_f0 = _block_ffn_delta(self.local_0, self.dar_routers[0](h, d_stack))
        h = h + d_f0
        d_stack = mx.concatenate([d_stack, d_f0[None]], axis=0)

        h_fg_in = self.dar_routers[1](h, d_stack)
        y_fg = self._ckpt_fg2(h_fg_in) if do_ckpt else self.fg2_branch(h_fg_in)
        d_fg = y_fg - h_fg_in
        h = h + d_fg
        d_stack = mx.concatenate([d_stack, d_fg[None]], axis=0)

        d_a1 = _local_attn_delta(self.local_1, self.dar_routers[2](h, d_stack), swa_mask, v0=None)
        h = h + d_a1
        d_stack = mx.concatenate([d_stack, d_a1[None]], axis=0)

        d_f1 = _block_ffn_delta(self.local_1, self.dar_routers[3](h, d_stack))
        h = h + d_f1
        d_stack = mx.concatenate([d_stack, d_f1[None]], axis=0)

        gk, gv = self._build_global_kv_nope(h, v0=None)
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

        if do_ckpt:
            h, d_stack = self._ckpt_pair_dar(self.global_2, self.local_3, 4, h, d_stack, k_all, v_all, g_mask, log_pos, swa_mask)
            h, d_stack = self._ckpt_pair_dar(self.global_4, self.local_5, 8, h, d_stack, k_all, v_all, g_mask, log_pos, swa_mask)
        else:
            h, d_stack = self._run_pair_dar(self.global_2, self.local_3, 4, h, d_stack, k_all, v_all, g_mask, log_pos, swa_mask)
            h, d_stack = self._run_pair_dar(self.global_4, self.local_5, 8, h, d_stack, k_all, v_all, g_mask, log_pos, swa_mask)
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
        out: Dict[str, float] = {}
        if self.use_delta_attnres:
            gs = [mx.abs(r.gate_scale.astype(mx.float32))[0] for r in self.dar_routers]
            qs = [mx.sqrt(mx.mean(r.query.astype(mx.float32) ** 2)) for r in self.dar_routers]
            gm, qm = mx.mean(mx.stack(gs)), mx.mean(mx.stack(qs))
            mx.eval(gm, qm)
            out["dar_g_abs_mean"] = round(float(gm.item()), 4)
            out["dar_q_rms"] = round(float(qm.item()), 4)
        if self.use_gdn2_neg:
            bk = mx.mean(2.0 * mx.sigmoid(self.fg2_branch.fg2_gate_bk.bias.astype(mx.float32)))
            bv = mx.mean(mx.sigmoid(self.fg2_branch.fg2_gate_bv.bias.astype(mx.float32)))
            al = mx.mean(mx.sigmoid(self.fg2_branch.fg2_gate_alpha.bias.astype(mx.float32)))
            mx.eval(bk, bv, al)
            out["gdn2_bk_bias_mean"] = round(float(bk.item()), 4)
            out["gdn2_bv_bias_mean"] = round(float(bv.item()), 4)
            out["gdn2_alpha_bias_mean"] = round(float(al.item()), 4)
        if self.use_engram_lite:
            wv = mx.sqrt(mx.mean(self.engram.w_v.weight.astype(mx.float32) ** 2))
            cw = mx.max(mx.abs(self.engram.engram_conv_w.astype(mx.float32)))
            mx.eval(wv, cw)
            out["engram_wv_rms"] = round(float(wv.item()), 4)
            out["engram_conv_max"] = round(float(cw.item()), 4)
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        return {"total": total}


class StaticBReCDM6LM54Engine:
    """Compiled sync-free Metal static-KV/ring/Canon/FG2/(Engram|DAR) decode engine (<2e-4 FP32 parity)."""

    def __init__(self, model: BReCDM6LM54Model, global_cap: int = 4096):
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

        def _local_attn_step(block: FairLocalSWABlock, x, rk, rv, pos_arr, b_ca, v0=None):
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
            delta = block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            return delta, new_rk, new_rv, n_ca, v_raw

        def _global_attn_step(block: FairGlobalNoPEBlock, x, glb_k, glb_v, g_mask, pos_arr, b_ca):
            h_n1 = block.norm1(x)
            h, n_ca = block.canon_a.step_one(h_n1, b_ca)
            q = block.q_norm(block.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3))
            log_p = mx.log1p(pos_arr.astype(mx.float32) / 128.0)
            q = q * (1.0 + nn.softplus(block.ssmax_s) * log_p).astype(q.dtype)
            out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=block.scale, mask=g_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            delta = block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            return delta, n_ca

        def _ffn_step(block, x, b_cc):
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            return block.ffn(hc), n_cc

        if not m.use_delta_attnres:
            def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, eng_u, eng_cb):
                x = e_eff[tok_id]
                d0, rk0, rv0, b0, v0 = _local_attn_step(m.local_0, x, rk_s[0], rv_s[0], pos_arr, cbuf[0], v0=None)
                h = x + d0
                df0, b1 = _ffn_step(m.local_0, h, cbuf[1])
                h = h + df0

                if m.use_engram_lite:
                    h, eng_u, eng_cb = m.engram.step_one(h, tok_id, eng_u, eng_cb)

                h, fg2_s = m.fg2_branch.step_one(h, fg2_s)

                d1, rk1, rv1, b2, _ = _local_attn_step(m.local_1, h, rk_s[1], rv_s[1], pos_arr, cbuf[2], v0=v0)
                h = h + d1
                df1, b3 = _ffn_step(m.local_1, h, cbuf[3])
                h = h + df1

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

                dg2, b4 = _global_attn_step(m.global_2, h, glb_k, glb_v, g_mask, pos_arr, cbuf[4])
                h = h + dg2
                df2, b5 = _ffn_step(m.global_2, h, cbuf[5])
                h = h + df2

                d3, rk3, rv3, b6, _ = _local_attn_step(m.local_3, h, rk_s[2], rv_s[2], pos_arr, cbuf[6], v0=v0)
                h = h + d3
                df3, b7 = _ffn_step(m.local_3, h, cbuf[7])
                h = h + df3

                dg4, b8 = _global_attn_step(m.global_4, h, glb_k, glb_v, g_mask, pos_arr, cbuf[8])
                h = h + dg4
                df4, b9 = _ffn_step(m.global_4, h, cbuf[9])
                h = h + df4

                d5, rk5, rv5, b10, _ = _local_attn_step(m.local_5, h, rk_s[3], rv_s[3], pos_arr, cbuf[10], v0=v0)
                h = h + d5
                df5, b11 = _ffn_step(m.local_5, h, cbuf[11])
                h = h + df5

                logits = (m.core_norm(h) @ e_eff.T)[0, 0]
                new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
                new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
                new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
                return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, eng_u, eng_cb
        else:
            def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, eng_u, eng_cb):
                x = e_eff[tok_id]
                ds = x[None]

                d0, rk0, rv0, b0, _ = _local_attn_step(m.local_0, x, rk_s[0], rv_s[0], pos_arr, cbuf[0], v0=None)
                h = x + d0
                ds = mx.concatenate([ds, d0[None]], axis=0)

                df0, b1 = _ffn_step(m.local_0, m.dar_routers[0](h, ds), cbuf[1])
                h = h + df0
                ds = mx.concatenate([ds, df0[None]], axis=0)

                h_fg_in = m.dar_routers[1](h, ds)
                y_fg, fg2_s = m.fg2_branch.step_one(h_fg_in, fg2_s)
                d_fg = y_fg - h_fg_in
                h = h + d_fg
                ds = mx.concatenate([ds, d_fg[None]], axis=0)

                d1, rk1, rv1, b2, _ = _local_attn_step(m.local_1, m.dar_routers[2](h, ds), rk_s[1], rv_s[1], pos_arr, cbuf[2], v0=None)
                h = h + d1
                ds = mx.concatenate([ds, d1[None]], axis=0)

                df1, b3 = _ffn_step(m.local_1, m.dar_routers[3](h, ds), cbuf[3])
                h = h + df1
                ds = mx.concatenate([ds, df1[None]], axis=0)

                hn = m.global_kv_norm(h)
                gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3))
                gv = m.global_v_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
                slot_pos = pos_arr + 1
                is_g = (g_idx == slot_pos)[None, None, :, None]
                glb_k = mx.where(is_g, gk, glb_k)
                glb_v = mx.where(is_g, gv, glb_v)
                zero = mx.array(0.0, dtype=x.dtype)
                neg = mx.array(-1e9, dtype=x.dtype)
                g_mask = mx.where(g_idx <= slot_pos, zero, neg)[None, None, None, :]

                dg2, b4 = _global_attn_step(m.global_2, m.dar_routers[4](h, ds), glb_k, glb_v, g_mask, pos_arr, cbuf[4])
                h = h + dg2
                ds = mx.concatenate([ds, dg2[None]], axis=0)

                df2, b5 = _ffn_step(m.global_2, m.dar_routers[5](h, ds), cbuf[5])
                h = h + df2
                ds = mx.concatenate([ds, df2[None]], axis=0)

                d3, rk3, rv3, b6, _ = _local_attn_step(m.local_3, m.dar_routers[6](h, ds), rk_s[2], rv_s[2], pos_arr, cbuf[6], v0=None)
                h = h + d3
                ds = mx.concatenate([ds, d3[None]], axis=0)

                df3, b7 = _ffn_step(m.local_3, m.dar_routers[7](h, ds), cbuf[7])
                h = h + df3
                ds = mx.concatenate([ds, df3[None]], axis=0)

                dg4, b8 = _global_attn_step(m.global_4, m.dar_routers[8](h, ds), glb_k, glb_v, g_mask, pos_arr, cbuf[8])
                h = h + dg4
                ds = mx.concatenate([ds, dg4[None]], axis=0)

                df4, b9 = _ffn_step(m.global_4, m.dar_routers[9](h, ds), cbuf[9])
                h = h + df4
                ds = mx.concatenate([ds, df4[None]], axis=0)

                d5, rk5, rv5, b10, _ = _local_attn_step(m.local_5, m.dar_routers[10](h, ds), rk_s[3], rv_s[3], pos_arr, cbuf[10], v0=None)
                h = h + d5
                ds = mx.concatenate([ds, d5[None]], axis=0)

                df5, b11 = _ffn_step(m.local_5, m.dar_routers[11](h, ds), cbuf[11])
                h = h + df5

                logits = (m.core_norm(h) @ e_eff.T)[0, 0]
                new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
                new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
                new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
                return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, eng_u, eng_cb

        self.c_step = mx.compile(step_fn)

    def _prefill_local_attn(self, block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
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
        delta = block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        rk, rv = _scatter_ring(k, v, self.W)
        return delta, rk, rv, ca_buf, v_raw

    def _prefill_global_attn(self, block: FairGlobalNoPEBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        delta = block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        return delta, ca_buf

    def _prefill_ffn(self, block, x: mx.array):
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        return block.ffn(block.canon_c(h_n2)), cc_buf

    def prefill(self, token_ids: mx.array, n_loops: int = 1) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)

        eng_u = mx.zeros((1, 2), dtype=mx.uint32)
        eng_cb = mx.zeros((1, 3, self.cfg.d_model), dtype=x.dtype)

        if not m.use_delta_attnres:
            d0, rk0, rv0, b0, v0 = self._prefill_local_attn(m.local_0, x, swa_mask, v0=None)
            h = x + d0
            df0, b1 = self._prefill_ffn(m.local_0, h)
            h = h + df0

            if m.use_engram_lite:
                h, eng_u, eng_cb = m.engram.forward_with_state(h, token_ids)

            h, fg2_s = m.fg2_branch.forward_with_state(h)

            d1, rk1, rv1, b2, _ = self._prefill_local_attn(m.local_1, h, swa_mask, v0=v0)
            h = h + d1
            df1, b3 = self._prefill_ffn(m.local_1, h)
            h = h + df1

            gk_t, gv_t = m._build_global_kv_nope(h, v0)
        else:
            ds = x[None]
            d0, rk0, rv0, b0, _ = self._prefill_local_attn(m.local_0, x, swa_mask, v0=None)
            h = x + d0
            ds = mx.concatenate([ds, d0[None]], axis=0)

            df0, b1 = self._prefill_ffn(m.local_0, m.dar_routers[0](h, ds))
            h = h + df0
            ds = mx.concatenate([ds, df0[None]], axis=0)

            h_fg_in = m.dar_routers[1](h, ds)
            y_fg, fg2_s = m.fg2_branch.forward_with_state(h_fg_in)
            d_fg = y_fg - h_fg_in
            h = h + d_fg
            ds = mx.concatenate([ds, d_fg[None]], axis=0)

            d1, rk1, rv1, b2, _ = self._prefill_local_attn(m.local_1, m.dar_routers[2](h, ds), swa_mask, v0=None)
            h = h + d1
            ds = mx.concatenate([ds, d1[None]], axis=0)

            df1, b3 = self._prefill_ffn(m.local_1, m.dar_routers[3](h, ds))
            h = h + df1
            ds = mx.concatenate([ds, df1[None]], axis=0)

            v0 = None
            gk_t, gv_t = m._build_global_kv_nope(h, v0=None)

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

        if not m.use_delta_attnres:
            dg2, b4 = self._prefill_global_attn(m.global_2, h, k_all, v_all, g_mask, log_pos)
            h = h + dg2
            df2, b5 = self._prefill_ffn(m.global_2, h)
            h = h + df2

            d3, rk3, rv3, b6, _ = self._prefill_local_attn(m.local_3, h, swa_mask, v0=v0)
            h = h + d3
            df3, b7 = self._prefill_ffn(m.local_3, h)
            h = h + df3

            dg4, b8 = self._prefill_global_attn(m.global_4, h, k_all, v_all, g_mask, log_pos)
            h = h + dg4
            df4, b9 = self._prefill_ffn(m.global_4, h)
            h = h + df4

            d5, rk5, rv5, b10, _ = self._prefill_local_attn(m.local_5, h, swa_mask, v0=v0)
            h = h + d5
            df5, b11 = self._prefill_ffn(m.local_5, h)
            h = h + df5
        else:
            dg2, b4 = self._prefill_global_attn(m.global_2, m.dar_routers[4](h, ds), k_all, v_all, g_mask, log_pos)
            h = h + dg2
            ds = mx.concatenate([ds, dg2[None]], axis=0)
            df2, b5 = self._prefill_ffn(m.global_2, m.dar_routers[5](h, ds))
            h = h + df2
            ds = mx.concatenate([ds, df2[None]], axis=0)

            d3, rk3, rv3, b6, _ = self._prefill_local_attn(m.local_3, m.dar_routers[6](h, ds), swa_mask, v0=None)
            h = h + d3
            ds = mx.concatenate([ds, d3[None]], axis=0)
            df3, b7 = self._prefill_ffn(m.local_3, m.dar_routers[7](h, ds))
            h = h + df3
            ds = mx.concatenate([ds, df3[None]], axis=0)

            dg4, b8 = self._prefill_global_attn(m.global_4, m.dar_routers[8](h, ds), k_all, v_all, g_mask, log_pos)
            h = h + dg4
            ds = mx.concatenate([ds, dg4[None]], axis=0)
            df4, b9 = self._prefill_ffn(m.global_4, m.dar_routers[9](h, ds))
            h = h + df4
            ds = mx.concatenate([ds, df4[None]], axis=0)

            d5, rk5, rv5, b10, _ = self._prefill_local_attn(m.local_5, m.dar_routers[10](h, ds), swa_mask, v0=None)
            h = h + d5
            ds = mx.concatenate([ds, d5[None]], axis=0)
            df5, b11 = self._prefill_ffn(m.local_5, m.dar_routers[11](h, ds))
            h = h + df5

        logits = m.core_norm(h) @ self.e_eff.T
        return logits, {
            "rk_s": mx.stack([rk0, rk1, rk3, rk5], axis=0),
            "rv_s": mx.stack([rv0, rv1, rv3, rv5], axis=0),
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0),
            "fg2_s": fg2_s,
            "eng_u": eng_u,
            "eng_cb": eng_cb,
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
            state["eng_u"],
            state["eng_cb"],
        ) = self.c_step(
            tok_arr,
            pos_arr,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["eng_u"],
            state["eng_cb"],
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        engram_bytes = (3 * self.cfg.d_model * 2 + 8) if self.model.use_engram_lite else 0
        return round((kv_bytes + canon_bytes + fg2_bytes + engram_bytes) / 1024.0, 2)


def build_m54_model(job_key: str, seq_len: int, vocab_bytes_np: np.ndarray) -> Tuple[BReCDM6LM54Model, FairHybridConfig]:
    cfg = make_dm6l_9m_config(seq_len=seq_len)
    if job_key == "dm6l_v2_dar":
        cfg.name = "brec-dm6l-m54a-dar-9m"
        return BReCDM6LM54Model(cfg, vocab_bytes_np, use_delta_attnres=True), cfg
    if job_key == "dm6l_v2_gdn2":
        cfg.name = "brec-dm6l-m54b-gdn2-neg-9m"
        return BReCDM6LM54Model(cfg, vocab_bytes_np, use_gdn2_neg=True), cfg
    if job_key == "dm6l_v2_engram":
        cfg.name = "brec-dm6l-m54c-engram-lite-9m"
        cfg.d_ffn = 768  # -25% dense FFN compute -> iso-speed / faster active compute
        return BReCDM6LM54Model(cfg, vocab_bytes_np, use_engram_lite=True), cfg
    raise ValueError(f"Unknown M54 job_key: {job_key}")
