"""
Milestone 30B (Stage 1 — BReC-v14 4-Way Isolated Innovation Lab):
Every variant subclasses MorphLoopV131Model (1-D scalars, AMP-safe, 100% same base stack)
and isolates ONE late-2026 architectural mechanism:
  - Lab A (MorphLoopV14AInfiLoopModel): Streaming O(1)-memory Content-Weighted Loop Attention
    Residuals (InfiLoop / LoopRes) with learned temporal decay replacing static PARCAE.
  - Lab B (MorphLoopV14BHybridFG2Model): Exact Parallel-Chunked Decoupled Gated Delta Rule
    (FG2-GDN+) state branch in Prelude via exact 5-step 32x32 WY inverse (I + A)^(-1).
  - Lab C (MorphLoopV14CLngramModel): Sparse Top-4 Latent Bigram Conditional Memory (Lngram)
    with content gating inside Prelude (0 KB KV, zero CPU hash tables).
  - Lab D (MorphLoopV14DCKSAModel): C-KSA 4:1 Salience-Pooled Global Summary Bank +
    Progressive SWA Window (32 -> 64 -> 128), cutting Global KV & Global Attn FLOPs by 4x.
"""
import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.morphloop import make_swa_mask
from brec.morphloop_v13 import MorphLoopV13Config
from brec.morphloop_v13_1 import MorphLoopV131Model, assert_no_zero_dim_params
from brec.morphloop_v13_lab import MorphLoopCanonVResBlock, NoPEGlobalSSMaxSinkCanonBlock


def _compute_loss_from_parts(
    model,
    token_ids: mx.array,
    tok_byte_lens: mx.array,
    h_final: mx.array,
    e_eff: mx.array,
    h_r1: Optional[mx.array],
    h_r2: Optional[mx.array],
    swa_mask: mx.array,
    v0: mx.array,
    include_mtp: bool,
    n_loops: int,
    anytime_w1: float,
    anytime_w2: float,
) -> Tuple[mx.array, mx.array, mx.array]:
    B, L = token_ids.shape
    targets = token_ids[:, 1:]
    ce_ntp = nn.losses.cross_entropy(h_final[:, :-1, :] @ e_eff.T, targets, reduction="none").astype(mx.float32)
    n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
    total_loss = mx.mean(ce_ntp)
    exact_bpb = mx.sum(ce_ntp) / (n_bytes * math.log(2.0))

    if include_mtp and model.cfg.mtp_heads > 0 and model.cfg.mtp_weight > 0.0:
        per_w = model.cfg.mtp_weight / float(model.cfg.mtp_heads)
        for k_idx, head in enumerate(model.mtp_heads):
            shift = k_idx + 2
            if L > shift:
                total_loss = total_loss + per_w * nn.losses.cross_entropy(
                    head(h_final[:, :-shift, :]) @ e_eff.T, token_ids[:, shift:], reduction="mean"
                ).astype(mx.float32)

    if n_loops >= 2 and h_r1 is not None and anytime_w1 > 0.0:
        h1_out = model.core_norm(model.coda(h_r1[:1], swa_mask=swa_mask, v0=v0[:1]))
        total_loss = total_loss + float(anytime_w1) * nn.losses.cross_entropy(
            h1_out[:, :-1, :] @ e_eff.T, targets[:1], reduction="mean"
        ).astype(mx.float32)
    if n_loops >= 3 and h_r2 is not None and anytime_w2 > 0.0:
        h2_out = model.core_norm(model.coda(h_r2[:1], swa_mask=swa_mask, v0=v0[:1]))
        total_loss = total_loss + float(anytime_w2) * nn.losses.cross_entropy(
            h2_out[:, :-1, :] @ e_eff.T, targets[:1], reduction="mean"
        ).astype(mx.float32)
    return total_loss, exact_bpb, n_bytes


# ======================================================================================
# LAB A: InfiLoop — Streaming O(1)-Memory Content-Weighted Loop Attention Residuals
# ======================================================================================

class RecurrentCoreV14AInfiLoop(nn.Module):
    """Replaces static PARCAE with exact O(1)-memory online softmax over all prior loop iterates."""

    def __init__(self, cfg: MorphLoopV13Config):
        super().__init__()
        r_scale = 1.0 / float(max(1, cfg.n_loops))
        self.d_model = cfg.d_model
        self.loop_local = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, resid_scale=r_scale, use_v_res=True,
        )
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        # InfiLoop parameters (only 2*D + 2 scalars, ALL ndim >= 1)
        self.iter_norm = nn.RMSNorm(cfg.d_model)
        self.loop_q = mx.zeros((1, 1, cfg.d_model), dtype=mx.float32)
        self.loop_decay_raw = mx.array([0.5], dtype=mx.float32)  # softplus(0.5) ~= 0.97 recency bias at init
        self.step_scale = mx.ones((1,), dtype=mx.float32)

    def _score_iter(self, z: mx.array) -> mx.array:
        zn = self.iter_norm(z).astype(mx.float32)
        q = self.loop_q.astype(mx.float32)
        return mx.sum(zn * q, axis=-1, keepdims=True) * (self.d_model ** -0.5)

    def init_stream(self, z0: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        s0 = self._score_iter(z0)
        return s0, mx.ones_like(s0), z0.astype(mx.float32)

    def push_stream(
        self, m: mx.array, den: mx.array, num: mx.array, z_new: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array]:
        lam = nn.softplus(self.loop_decay_raw.astype(mx.float32))
        m_old = m - lam
        s_new = self._score_iter(z_new)
        m_new = mx.maximum(m_old, s_new)
        w_old = mx.exp(m_old - m_new)
        w_new = mx.exp(s_new - m_new)
        den_new = den * w_old + w_new
        num_new = num * w_old + z_new.astype(mx.float32) * w_new
        return m_new, den_new, num_new

    def step_later_hoisted(
        self,
        m: mx.array,
        den: mx.array,
        num: mx.array,
        v0: mx.array,
        k_all: mx.array,
        v_all: mx.array,
        g_mask: mx.array,
        log_pos: mx.array,
        swa_mask: mx.array,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h_in = (num / mx.maximum(den, 1e-6)).astype(v0.dtype)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        z_next = h_in + self.step_scale.astype(h_in.dtype) * (h_out - h_in)
        return self.push_stream(m, den, num, z_next)


class MorphLoopV14AInfiLoopModel(MorphLoopV131Model):
    """Lab A: BReC-v13.1 with Streaming InfiLoop Attention Residuals replacing static PARCAE."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.rec = RecurrentCoreV14AInfiLoop(cfg)
        assert_no_zero_dim_params(self)

    def _ckpt_step_infiloop(self, m, den, num, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(rec_params, m_i, d_i, n_i, v0_i, ka, va, gm, lp, sm):
            self.rec.update(rec_params)
            return self.rec.step_later_hoisted(m_i, d_i, n_i, v0_i, ka, va, gm, lp, sm)
        return mx.checkpoint(_inner)(
            self.rec.trainable_parameters(), m, den, num, v0, k_all, v_all, g_mask, log_pos, swa_mask
        )

    def _forward_all(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        m_st, den_st, num_st = self.rec.init_stream(h0)

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        gk, gv = self._build_global_kv_nope(h_mid0, v0)

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(gk.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(gv.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h_out0 = lg.forward_hoisted(h_mid0, k_all, v_all, g_mask, log_pos)
        z1 = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        m_st, den_st, num_st = self.rec.push_stream(m_st, den_st, num_st, z1)
        h_r1 = (num_st / mx.maximum(den_st, 1e-6)).astype(x.dtype)
        h_r2 = None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                m_st, den_st, num_st = self._ckpt_step_infiloop(m_st, den_st, num_st, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                m_st, den_st, num_st = self.rec.step_later_hoisted(m_st, den_st, num_st, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = (num_st / mx.maximum(den_st, 1e-6)).astype(x.dtype)

        h_read = (num_st / mx.maximum(den_st, 1e-6)).astype(x.dtype)
        h_final = self.core_norm(self.coda(h_read, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def forward_hidden(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        h_final, e_eff, *_ = self._forward_all(token_ids, e_eff, n_loops_override, zero_char, zero_eid, use_checkpoint)
        return h_final, e_eff

    def compute_loss_with_anytime(self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None, use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint
        )
        return _compute_loss_from_parts(self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0, include_mtp, n_loops, anytime_w1, anytime_w2)


# ======================================================================================
# LAB B: FG2-GDN+ — Exact Parallel-Chunked Decoupled Gated Delta Rule State Branch
# ======================================================================================

class DecoupledFG2DeltaBranch(nn.Module):
    """
    Exact Chunkwise Parallel Decoupled Gated Delta Rule (FG2-GDN+ style, 2026):
      S_t = alpha_t * S_{t-1} * (I - beta_k_t * k_t k_t^T) + beta_v_t * v_t k_t^T
      o_t = S_t @ q_t
    Uses exact 5-step Neumann doubling (I+A)^(-1) = (I-A)(I+A^2)(I+A^4)(I+A^8)(I+A^16)
    for C=32 strictly lower-triangular A (since A^32 == 0). Zero CPU fallbacks, 8 KB fixed state!
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 32):
        super().__init__()
        assert chunk_size == 32, "Exact 5-step Neumann doubling is specialized for chunk_size=32"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        self.fg2_gate_alpha = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_alpha.bias = mx.full((n_heads,), 2.0)   # slow persistent memory (~0.88)
        self.fg2_gate_bk = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bk.bias = mx.full((n_heads,), -1.0)     # decoupled erase gate
        self.fg2_gate_bv = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bv.bias = mx.full((n_heads,), -1.0)     # decoupled write gate

        self.out_norm = nn.RMSNorm(inner)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, inner), dtype=mx.float32)  # exact identity at step 0

        idx = mx.arange(chunk_size, dtype=mx.int32)
        self._eye = mx.eye(chunk_size, dtype=mx.float32)
        self._strict_lower = idx[:, None] > idx[None, :]
        self._causal_lower = idx[:, None] >= idx[None, :]

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).transpose(0, 2, 1).astype(mx.float32))
        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).transpose(0, 2, 1).astype(mx.float32))
        return q, k, v, alpha, beta_k, beta_v

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        """Exact token-by-token O(1) recurrence reference (used to verify chunkwise parity)."""
        B, L, _ = x.shape
        q, k, v, alpha, beta_k, beta_v = self._project_inputs(x)
        S = mx.zeros((B, self.n_heads, self.d_head, self.d_head), dtype=mx.float32)
        outs = []
        for t in range(L):
            a_t = alpha[:, :, t, None, None]
            bk_t = beta_k[:, :, t, None, None]
            bv_t = beta_v[:, :, t, None, None]
            k_t = k[:, :, t, :]   # (B, H, D)
            v_t = v[:, :, t, :]
            q_t = q[:, :, t, :]
            sk = mx.sum(S * k_t[:, :, None, :], axis=-1)  # (B, H, D) = S @ k_t
            u_t = bv_t[..., 0] * v_t - (a_t * bk_t)[..., 0] * sk
            S = a_t * S + u_t[:, :, :, None] * k_t[:, :, None, :]
            o_t = mx.sum(S * q_t[:, :, None, :], axis=-1)
            outs.append(o_t)
        o_all = mx.stack(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.d_head)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)))

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v = self._project_inputs(x)
        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
            alpha = mx.pad(alpha, [(0, 0), (0, 0), (0, pad)], constant_values=1.0)
            beta_k = mx.pad(beta_k, [(0, 0), (0, 0), (0, pad)], constant_values=0.0)
            beta_v = mx.pad(beta_v, [(0, 0), (0, 0), (0, pad)], constant_values=0.0)

        L_pad = L + pad
        N = L_pad // C
        H, D = self.n_heads, self.d_head
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        v = v.reshape(B, H, N, C, D)
        alpha = alpha.reshape(B, H, N, C)
        beta_k = beta_k.reshape(B, H, N, C)
        beta_v = beta_v.reshape(B, H, N, C)

        log_a = mx.log(mx.maximum(alpha, 1e-4))
        g = mx.cumsum(log_a, axis=-1)                            # (B, H, N, C)
        gamma = mx.exp(g)
        g_diff = g[..., :, None] - g[..., None, :]               # (B, H, N, C, C)
        Gamma_strict = mx.where(self._strict_lower, mx.exp(mx.where(self._strict_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)
        Gamma_causal = mx.where(self._causal_lower, mx.exp(mx.where(self._causal_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)

        kk = mx.matmul(k, k.swapaxes(-1, -2))
        A = (beta_k[..., :, None] * Gamma_strict) * kk           # strictly lower triangular (B, H, N, C, C)

        # Exact 5-step Neumann inverse (I + A)^(-1) for C=32
        I = self._eye
        T = I - A
        P = mx.matmul(A, A)
        T = mx.matmul(T, I + P)
        P = mx.matmul(P, P)
        T = mx.matmul(T, I + P)
        P = mx.matmul(P, P)
        T = mx.matmul(T, I + P)
        P = mx.matmul(P, P)
        T = mx.matmul(T, I + P)

        W = mx.matmul(T, (gamma * beta_k)[..., None] * k)        # (B, H, N, C, D)
        U = mx.matmul(T, beta_v[..., None] * v)                  # (B, H, N, C, D)
        qk_g = mx.matmul(q, k.swapaxes(-1, -2)) * Gamma_causal   # (B, H, N, C, C)

        g_end = g[..., -1:]                                      # (B, H, N, 1)
        gamma_end = mx.exp(g_end)[..., None]                     # (B, H, N, 1, 1)
        k_decay = k * mx.exp(mx.minimum(g_end - g, 0.0))[..., None]

        # Fast inter-chunk recurrence over only N = L/32 steps
        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - mx.matmul(W[:, :, c], S.swapaxes(-1, -2))
            o_c = mx.matmul(q[:, :, c] * gamma[:, :, c, :, None], S.swapaxes(-1, -2)) + mx.matmul(qk_g[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = gamma_end[:, :, c] * S + mx.matmul(u_tilde.swapaxes(-1, -2), k_decay[:, :, c])

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)))


class MorphLoopV14BHybridFG2Model(MorphLoopV131Model):
    """Lab B: BReC-v13.1 + Exact Parallel-Chunked Decoupled FG2-GDN+ State Stream after Prelude."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = DecoupledFG2DeltaBranch(cfg.d_model, n_heads=4, d_head=32, chunk_size=32)
        assert_no_zero_dim_params(self)

    def _forward_all(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h0)  # Persistent cross-token decoupled Delta-Rule state stream!

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        gk, gv = self._build_global_kv_nope(h_mid0, v0)

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(gk.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(gv.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h_out0 = lg.forward_hoisted(h_mid0, k_all, v_all, g_mask, log_pos)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        h_r1, h_r2 = h, None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def forward_hidden(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        h_final, e_eff, *_ = self._forward_all(token_ids, e_eff, n_loops_override, zero_char, zero_eid, use_checkpoint)
        return h_final, e_eff

    def compute_loss_with_anytime(self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None, use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint
        )
        return _compute_loss_from_parts(self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0, include_mtp, n_loops, anytime_w1, anytime_w2)


# ======================================================================================
# LAB C: Lngram — Sparse Top-4 Latent Bigram Conditional Memory (May 2026)
# ======================================================================================

class LatentNGramMemory(nn.Module):
    """
    Strictly causal Latent Bigram Conditional Memory (Lngram):
      - Projects [RMSNorm(x_t), RMSNorm(x_{t-1})] into H=4 latent routing keys.
      - Retrieves Top-4 sparse latent memory slots per head from learned (H, M=256, d_v=48) banks.
      - Modulates output with a content gate and zero-init output projection (exact identity at step 0).
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_slots: int = 256, d_key: int = 32, d_val: int = 48, top_k: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.n_slots = n_slots
        self.d_key = d_key
        self.d_val = d_val
        self.top_k = top_k

        self.norm_cur = nn.RMSNorm(d_model)
        self.norm_prev = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(2 * d_model, n_heads * d_key, bias=False)
        self.lngram_keys = mx.random.normal((n_heads, n_slots, d_key)) * 0.05
        self.lngram_vals = mx.random.normal((n_heads, n_slots, d_val)) * 0.05
        self.lngram_scale = mx.array([8.0], dtype=mx.float32)  # 1-D (1,)

        self.lngram_gate = nn.Linear(d_model, d_model, bias=True)
        self.lngram_gate.bias = mx.full((d_model,), -1.0)
        self.o_proj = nn.Linear(n_heads * d_val, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, n_heads * d_val), dtype=mx.float32)
        self._h_offs = (mx.arange(n_heads, dtype=mx.int32) * n_slots)[None, None, :, None]

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        x_prev = mx.concatenate([mx.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
        big = mx.concatenate([self.norm_cur(x), self.norm_prev(x_prev)], axis=-1)

        q = self.q_proj(big).reshape(B, L, self.n_heads, self.d_key).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = self.lngram_keys.astype(mx.float32)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        # (B, L, H, M)
        scores = mx.sum(q[:, :, :, None, :] * k[None, None, :, :, :], axis=-1) * self.lngram_scale.astype(mx.float32)
        top_idx = mx.stop_gradient(mx.argpartition(-scores, kth=self.top_k, axis=-1)[..., : self.top_k])
        top_sc = mx.take_along_axis(scores, top_idx, axis=-1)
        w = mx.softmax(top_sc, axis=-1).astype(x.dtype)

        flat_v = self.lngram_vals.reshape(self.n_heads * self.n_slots, self.d_val).astype(x.dtype)
        v_sel = flat_v[top_idx + self._h_offs]                               # (B, L, H, K, d_val)
        mem_out = mx.sum(v_sel * w[..., None], axis=3).reshape(B, L, self.n_heads * self.d_val)
        gate = mx.sigmoid(self.lngram_gate(x))
        return x + gate * self.o_proj(mem_out)


class MorphLoopV14CLngramModel(MorphLoopV131Model):
    """Lab C: BReC-v13.1 + Sparse Top-4 Latent Bigram Conditional Memory after Prelude."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.lngram = LatentNGramMemory(cfg.d_model, n_heads=4, n_slots=256, d_key=32, d_val=48, top_k=4)
        assert_no_zero_dim_params(self)

    def _forward_all(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.lngram(h0)  # Sparse Top-4 Latent N-Gram Conditional Memory

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        gk, gv = self._build_global_kv_nope(h_mid0, v0)

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(gk.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(gv.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h_out0 = lg.forward_hoisted(h_mid0, k_all, v_all, g_mask, log_pos)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        h_r1, h_r2 = h, None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def forward_hidden(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        h_final, e_eff, *_ = self._forward_all(token_ids, e_eff, n_loops_override, zero_char, zero_eid, use_checkpoint)
        return h_final, e_eff

    def compute_loss_with_anytime(self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None, use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint
        )
        return _compute_loss_from_parts(self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0, include_mtp, n_loops, anytime_w1, anytime_w2)


# ======================================================================================
# LAB D: C-KSA 4:1 Salience-Pooled Global Summary Bank + Progressive SWA (32->64->128)
# ======================================================================================

class MorphLoopV14DCKSAModel(MorphLoopV131Model):
    """
    Lab D: BReC-v13.1 upgraded with C-KSA 4:1 Salience-Pooled Global Summary Bank:
      - Compresses every completed 4-token block into 1 salience-weighted Global-NoPE KV slot.
      - Strictly causal: block b (tokens 4b..4b+3) is visible to query t iff 4b+3 <= t.
      - Cuts Global KV cache & Global Attention FLOPs by 4x (total 8 KB KV drops ~1260 KB -> ~500 KB),
        while Prelude/LoopLocal/Coda maintain 100% exact token-level SWA-128 local precision!
    """

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray, summary_block: int = 4):
        super().__init__(cfg, vocab_bytes_np)
        self.summary_block = int(summary_block)
        self.cksa_sal_proj = nn.Linear(cfg.d_model, 1, bias=False)
        self.cksa_sal_proj.weight = mx.zeros((1, cfg.d_model), dtype=mx.float32)  # uniform mean at step 0
        assert_no_zero_dim_params(self)

    def _build_cksa_global_kv(self, h_mid0: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array, int]:
        B, L, D = h_mid0.shape
        S = self.summary_block
        n_blk = L // S
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(h_mid0.dtype), (B, n_kv, 1, d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(v0.dtype), (B, n_kv, 1, d_head))
        if n_blk == 0:
            return sk, sv, 0

        L_use = n_blk * S
        hn = self.global_kv_norm(h_mid0[:, :L_use, :]).reshape(B, n_blk, S, D)
        sal = mx.softmax(self.cksa_sal_proj(hn).astype(mx.float32), axis=2).astype(hn.dtype)  # (B, n_blk, S, 1)
        h_sum = mx.sum(hn * sal, axis=2)                                                      # (B, n_blk, D)

        v0_blk = v0[:, :, :L_use, :].reshape(B, n_kv, n_blk, S, d_head)
        sal_v = sal.transpose(0, 3, 1, 2)[..., None]                                          # (B, 1, n_blk, S, 1)
        v0_sum = mx.sum(v0_blk * sal_v, axis=3)                                               # (B, n_kv, n_blk, d_head)

        gk_sum = self.global_k_norm(self.global_k_proj(h_sum).reshape(B, n_blk, n_kv, d_head).transpose(0, 2, 1, 3))
        gv_raw = self.global_v_proj(h_sum).reshape(B, n_blk, n_kv, d_head).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(gv_raw.dtype)
        gv_sum = (1.0 - lam) * gv_raw + lam * v0_sum

        return mx.concatenate([sk, gk_sum], axis=2), mx.concatenate([sv, gv_sum], axis=2), n_blk

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False,
        use_checkpoint=None, swa_window_override: Optional[int] = None,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        W = self.cfg.swa_window if swa_window_override is None else int(swa_window_override)
        swa_mask = make_swa_mask(L, W, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        k_all, v_all, n_blk = self._build_cksa_global_kv(h_mid0, v0)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        if n_blk > 0:
            blk_end = mx.concatenate(
                [mx.array([-1], dtype=mx.int32), mx.arange(n_blk, dtype=mx.int32) * self.summary_block + (self.summary_block - 1)],
                axis=0,
            )[None, :]
        else:
            blk_end = mx.array([[-1]], dtype=mx.int32)
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(blk_end <= row, zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h_out0 = self.rec.loop_global.forward_hoisted(h_mid0, k_all, v_all, g_mask, log_pos)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        h_r1, h_r2 = h, None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def forward_hidden(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        h_final, e_eff, *_ = self._forward_all(token_ids, e_eff, n_loops_override, zero_char, zero_eid, use_checkpoint)
        return h_final, e_eff

    def compute_loss_with_anytime(
        self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None,
        use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08, swa_window_override: Optional[int] = None,
    ):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint,
            swa_window_override=swa_window_override,
        )
        return _compute_loss_from_parts(self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0, include_mtp, n_loops, anytime_w1, anytime_w2)
