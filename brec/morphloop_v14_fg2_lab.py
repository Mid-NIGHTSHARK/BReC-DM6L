"""
Milestone 31 (Path 1 — FG2-GDN+ Mastery & Native-R=2 Compute Lab):
Builds directly on our M30B Lab B champion (PARCAE + FG2-GDN+, 1.0795 Code2K / 0.8803 Code8K / 2.75 8K PK):
  - Lab 31-A (MorphLoopV14FG2PlusModel): Upgrades FG2-GDN+ -> Householder FG2-GDN++:
      1. Causal depthwise k=4 conv + SiLU on Q, K, V (local n-gram associative keys/queries).
      2. Householder erase gate beta_k = 2 * sigmoid(...) in (0, 2) -> eigenvalues in (-1, 1]
         unlocking parity / modular state flips while keeping ||I - beta_k k k^T||_2 <= 1
         and exact 5-step C=32 Neumann WY inverse (I + A)^(-1).
      3. Data-dependent SiLU output gate (bias=1.0 init) before zero-init o_proj.
  - Lab 31-B (MorphLoopV14DualFG2Model): Adds a 2nd FG2-GDN+ branch right before Coda so
      Prelude tracks surface bindings while Coda carries post-loop reasoned state across tokens.
  - Lab 31-C: Uses exact Lab B (MorphLoopV14BHybridFG2Model) configured natively with n_loops=2
      (1/R = 0.5, 15% R=1 -> 85% R=2) to attack active compute & RAM directly.
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.morphloop import make_swa_mask
from brec.morphloop_v13 import MorphLoopV13Config
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v13_lab import CausalCanonK4
from brec.morphloop_v14_lab import (
    DecoupledFG2DeltaBranch,
    MorphLoopV14BHybridFG2Model,
    _compute_loss_from_parts,
)


class DecoupledFG2DeltaPlusBranch(DecoupledFG2DeltaBranch):
    """
    Householder FG2-GDN++:
      - Residual causal k=4 conv + SiLU on Q, K, V (reuses exact CausalCanonK4).
      - Erase gate beta_k = 2.0 * sigmoid(...) in (0, 2) for negative-eigenvalue state tracking.
      - Data-dependent SiLU output gate (bias=1.0 -> ~0.73 at Step 0 for healthy grads).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 32):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        inner = n_heads * d_head
        self.fg2_conv_q = CausalCanonK4(inner)
        self.fg2_conv_k = CausalCanonK4(inner)
        self.fg2_conv_v = CausalCanonK4(inner)

        # bias=-1.4 => 2 * sigmoid(-1.4) ~= 0.396 at init, freely expandable into (1.0, 2.0)
        self.fg2_gate_bk.bias = mx.full((n_heads,), -1.4)

        self.fg2_out_gate = nn.Linear(d_model, inner, bias=True)
        self.fg2_out_gate.bias = mx.full((inner,), 1.0)

    def _project_inputs_plus(self, x: mx.array):
        B, L, _ = x.shape
        h = self.norm(x)
        q_lin = nn.silu(self.fg2_conv_q(self.q_proj(h)))
        k_lin = nn.silu(self.fg2_conv_k(self.k_proj(h)))
        v_lin = nn.silu(self.fg2_conv_v(self.v_proj(h)))

        q = q_lin.reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        k = k_lin.reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        v = v_lin.reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).transpose(0, 2, 1).astype(mx.float32))
        beta_k = 2.0 * mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).transpose(0, 2, 1).astype(mx.float32))
        g_out = nn.silu(self.fg2_out_gate(h))
        return q, k, v, alpha, beta_k, beta_v, g_out

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        q, k, v, alpha, beta_k, beta_v, g_out = self._project_inputs_plus(x)
        S = mx.zeros((B, self.n_heads, self.d_head, self.d_head), dtype=mx.float32)
        outs = []
        for t in range(L):
            a_t = alpha[:, :, t, None, None]
            bk_t = beta_k[:, :, t, None, None]
            bv_t = beta_v[:, :, t, None, None]
            k_t = k[:, :, t, :]
            v_t = v[:, :, t, :]
            q_t = q[:, :, t, :]
            sk = mx.sum(S * k_t[:, :, None, :], axis=-1)
            u_t = bv_t[..., 0] * v_t - (a_t * bk_t)[..., 0] * sk
            S = a_t * S + u_t[:, :, :, None] * k_t[:, :, None, :]
            o_t = mx.sum(S * q_t[:, :, None, :], axis=-1)
            outs.append(o_t)
        o_all = mx.stack(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.d_head)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)) * g_out)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v, g_out = self._project_inputs_plus(x)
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
        g = mx.cumsum(log_a, axis=-1)
        gamma = mx.exp(g)
        g_diff = g[..., :, None] - g[..., None, :]
        Gamma_strict = mx.where(self._strict_lower, mx.exp(mx.where(self._strict_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)
        Gamma_causal = mx.where(self._causal_lower, mx.exp(mx.where(self._causal_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)

        kk = mx.matmul(k, k.swapaxes(-1, -2))
        A = (beta_k[..., :, None] * Gamma_strict) * kk

        # Exact 5-step Neumann inverse (I + A)^(-1) for C=32 (exact for all beta_k in (0, 2)!)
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

        W = mx.matmul(T, (gamma * beta_k)[..., None] * k)
        U = mx.matmul(T, beta_v[..., None] * v)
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
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)) * g_out)


class MorphLoopV14FG2PlusModel(MorphLoopV14BHybridFG2Model):
    """Lab 31-A: Exact Lab B (PARCAE) upgraded to Householder FG2-GDN++ (QKV Conv-k4 + beta_k∈(0,2) + OutGate)."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray, fg2_heads: int = 4, fg2_d_head: int = 32):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = DecoupledFG2DeltaPlusBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=32)
        assert_no_zero_dim_params(self)


class MorphLoopV14DualFG2Model(MorphLoopV14BHybridFG2Model):
    """Lab 31-B: Exact Lab B (PARCAE + Prelude FG2-GDN+) + 2nd Post-Loop FG2-GDN+ right before Coda."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray, fg2_heads: int = 4, fg2_d_head: int = 32):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = DecoupledFG2DeltaBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=32)
        self.fg2_coda = DecoupledFG2DeltaBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=32)
        assert_no_zero_dim_params(self)

    def _forward_all(self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h0)  # Pre-loop surface associative memory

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

        h = self.fg2_coda(h)  # Post-loop reasoned associative state carry
        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def compute_loss_with_anytime(self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None, use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint
        )
        return _compute_loss_from_parts(self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0, include_mtp, n_loops, anytime_w1, anytime_w2)
