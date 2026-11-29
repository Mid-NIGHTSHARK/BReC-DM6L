"""
Milestone 33 (Track A — BReC-v15 Round 1 Isolated Innovation Lab):
Every variant subclasses production BReCV14Model (v0.14.0-baseline) and isolates ONE mechanism:
  - Lab 33-A (BReCV15AKDAModel): Provably-Stable KDA-FG2 Associative State Branch
      (Kimi Delta Attention channel-wise key decay D_t=Diag(alpha_t) + GDN-2 channel-wise value
       write w_t + collinear scalar erase beta_k in (0,1) guaranteeing ||M_t||_2 <= 1 per
       Stable GDN-2 arXiv:2611.34051; exact 4-step C=16 Neumann WY inverse).
  - Lab 33-B (BReCV15BRLTModel): Rectified Flow Trajectory + Continuous Loop-Time FiLM (RLT-PARCAE)
      (arXiv:2611.16265 remaining-time schedule eta_k = 1/(R-k) + continuous (t_k, eta_k) FiLM
       conditioning + endpoint anytime supervision, preserving PARCAE channel-gated h0 anchor).
  - Lab 33-C (BReCV15CFastHopModel): Global-Only Later Loops ("Local-Once, Global-Refined")
      (Loop 0 runs Local+Global to build Depth-2 Global-NoPE KV; Loops 1..R-1 run Global-NoPE+Canon+FFN
       only — cutting 2 full SWA+FFN passes & 2 SWA KV rings while keeping all 3 global reasoning hops).
"""
import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v14_lab import _compute_loss_from_parts


# ======================================================================================
# LAB 33-A: Provably-Stable KDA-FG2 (Channel-Wise Key Decay + Channel-Wise Value Write)
# ======================================================================================

class StableKDAFG2Branch(nn.Module):
    """
    Exact Chunkwise-WY (C=16, 4-step exact Neumann doubling) KDA-FG2 Associative Memory:
      S_bar_t = S_{t-1} * Diag(alpha_t)                     (channel-wise key decay in (0,1)^d_k)
      u_t     = (w_t * v_t) - beta_k_t * (S_bar_t @ k_t)    (channel-wise write w_t, collinear scalar erase beta_k)
      S_t     = S_bar_t + u_t @ k_t^T                       (||M_t||_2 <= 1 provably; zero GDN-2 amplification!)
      o_t     = S_t @ q_t
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__()
        assert chunk_size == 16, "Exact 4-step Neumann doubling is specialized for chunk_size=16"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        # Channel-wise key log-decay (GDN-2 / KDA Eq. 12 parameterization, all ndim >= 1)
        self.fg2_gate_alpha = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_alpha.bias = mx.full((inner,), -2.0)         # softplus(-2.0) ~= 0.127 -> alpha ~= 0.88
        self.fg2_alpha_scale = mx.zeros((n_heads, d_head), dtype=mx.float32)

        # Collinear scalar erase gate (guarantees gamma == 0 -> non-expansive transition)
        self.fg2_gate_bk = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bk.bias = mx.full((n_heads,), -1.0)

        # Channel-wise value write gate (128 independent write gates at 7M)
        self.fg2_gate_bv = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_bv.bias = mx.full((inner,), -1.0)

        self.out_norm = nn.RMSNorm(inner)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, inner), dtype=mx.float32)

        idx = mx.arange(chunk_size, dtype=mx.int32)
        self._eye = mx.eye(chunk_size, dtype=mx.float32)
        self._strict_lower = idx[:, None] > idx[None, :]
        self._causal_lower = idx[:, None] >= idx[None, :]

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        # Strictly FP32 channel-wise log-decay g_step in [-4.0, -1e-5]
        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.0))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -4.0, -1e-5)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))  # (B, H, L)
        w_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, log_a, beta_k, w_v

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        """Exact token-by-token O(1) recurrence reference (used to prove chunkwise-WY parity)."""
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        q, k, v, log_a, beta_k, w_v = self._project_inputs(x)
        alpha = mx.exp(log_a)
        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        outs = []
        for t in range(L):
            a_t = alpha[:, :, t, :]      # (B, H, D)
            bk_t = beta_k[:, :, t, None] # (B, H, 1)
            wv_t = w_v[:, :, t, :]       # (B, H, D)
            k_t = k[:, :, t, :]
            v_t = v[:, :, t, :]
            q_t = q[:, :, t, :]
            S_bar = S * a_t[:, :, None, :]
            r_t = mx.sum(S_bar * k_t[:, :, None, :], axis=-1)
            u_t = (wv_t * v_t) - bk_t * r_t
            S = S_bar + u_t[:, :, :, None] * k_t[:, :, None, :]
            o_t = mx.sum(S * q_t[:, :, None, :], axis=-1)
            outs.append(o_t)
        o_all = mx.stack(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)))

    def forward_with_state(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        C = self.chunk_size
        H, D = self.n_heads, self.d_head
        pad = (C - (L % C)) % C
        q, k, v, log_a, beta_k, w_v = self._project_inputs(x)
        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
            log_a = mx.pad(log_a, [(0, 0), (0, 0), (0, pad), (0, 0)], constant_values=0.0)
            beta_k = mx.pad(beta_k, [(0, 0), (0, 0), (0, pad)], constant_values=0.0)
            w_v = mx.pad(w_v, [(0, 0), (0, 0), (0, pad), (0, 0)], constant_values=0.0)

        L_pad = L + pad
        N = L_pad // C
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        v = v.reshape(B, H, N, C, D)
        log_a = log_a.reshape(B, H, N, C, D)
        beta_k = beta_k.reshape(B, H, N, C)
        w_v = w_v.reshape(B, H, N, C, D)

        g = mx.cumsum(log_a, axis=-2)                                     # (B, H, N, C, D)
        gamma = mx.exp(g)                                                 # (B, H, N, C, D)
        g_diff = g[:, :, :, :, None, :] - g[:, :, :, None, :, :]          # (B, H, N, C, C, D)

        sl_mask = self._strict_lower[None, None, None, :, :, None]
        cl_mask = self._causal_lower[None, None, None, :, :, None]
        Gamma_strict = mx.where(sl_mask, mx.exp(mx.where(sl_mask, mx.minimum(g_diff, 0.0), 0.0)), 0.0)
        Gamma_causal = mx.where(cl_mask, mx.exp(mx.where(cl_mask, mx.minimum(g_diff, 0.0), 0.0)), 0.0)

        # Intra-chunk decayed inner products: sum_d k[j,d] * Gamma[i,j,d] * k[i,d]
        kk_strict = mx.sum(k[:, :, :, None, :, :] * Gamma_strict * k[:, :, :, :, None, :], axis=-1)
        A = beta_k[..., :, None] * kk_strict                              # strictly lower triangular (B, H, N, C, C)

        # Exact 4-step Neumann doubling (I + A)^(-1) for C=16 (since A^16 == 0)
        I = self._eye
        T = I - A
        P = mx.matmul(A, A)
        T = mx.matmul(T, I + P)
        P = mx.matmul(P, P)
        T = mx.matmul(T, I + P)
        P = mx.matmul(P, P)
        T = mx.matmul(T, I + P)

        K_w = (beta_k[..., None] * gamma) * k                             # (B, H, N, C, D)
        V_w = w_v * v                                                     # (B, H, N, C, D)
        W = mx.matmul(T, K_w)
        U = mx.matmul(T, V_w)

        qk_causal = mx.sum(k[:, :, :, None, :, :] * Gamma_causal * q[:, :, :, :, None, :], axis=-1)
        q_gamma = q * gamma

        g_end = g[:, :, :, -1:, :]                                        # (B, H, N, 1, D)
        gamma_end = mx.exp(g_end)                                         # (B, H, N, 1, D)
        k_decay = k * mx.exp(mx.minimum(g_end - g, 0.0))                  # (B, H, N, C, D)

        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - mx.matmul(W[:, :, c], S.swapaxes(-1, -2))
            o_c = mx.matmul(q_gamma[:, :, c], S.swapaxes(-1, -2)) + mx.matmul(qk_causal[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = S * gamma_end[:, :, c] + mx.matmul(u_tilde.swapaxes(-1, -2), k_decay[:, :, c])

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype))), S

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_state(x)[0]


class BReCV15AKDAModel(BReCV14Model):
    """Lab 33-A: BReC-v14 upgraded to Provably-Stable Channel-Wise Decay + Channel-Wise Write KDA-FG2."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = StableKDAFG2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


# ======================================================================================
# LAB 33-B: RLT-PARCAE — Rectified Flow Remaining-Time Schedule + Continuous Loop FiLM
# ======================================================================================

class BReCV15BRLTModel(BReCV14Model):
    """
    Lab 33-B: BReC-v14 upgraded with Rectified Looped Transformer (arXiv:2611.16265):
      - Continuous loop-time conditioning on [t_k = k/R, eta_k = 1/(R-k)] via zero-init FiLM MLP.
      - Remaining-time Rectified Flow advancement: h_{k+1} = h_in + (step_scale * eta_k) * (h_out - h_in).
      - Preserves PARCAE per-channel h0 re-injection (for FG2-GDN+ stability).
      - Applies gentle anytime CE directly to the loop's endpoint prediction h_out (exact RLT Eq. 3).
    """

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.rlt_time_w1 = nn.Linear(2, 64, bias=True)
        self.rlt_time_w2 = nn.Linear(64, 2 * cfg.d_model, bias=True)
        self.rlt_time_w2.weight = mx.zeros((2 * cfg.d_model, 64), dtype=mx.float32)
        self.rlt_time_w2.bias = mx.zeros((2 * cfg.d_model,), dtype=mx.float32)
        assert_no_zero_dim_params(self)

    def _time_film(self, loop_idx: int, n_loops: int, dtype) -> Tuple[mx.array, mx.array, float]:
        t_k = float(loop_idx) / float(max(1, n_loops))
        eta_k = 1.0 / float(max(1, n_loops - loop_idx))
        feat = mx.array([t_k, eta_k], dtype=dtype)
        gb = self.rlt_time_w2(nn.silu(self.rlt_time_w1(feat)))
        D = self.cfg.d_model
        gamma = gb[:D][None, None, :]
        beta = gb[D:][None, None, :]
        return gamma, beta, eta_k

    def _step_rlt_later(self, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask, loop_idx: int, n_loops: int):
        h_in = self.rec.contractive_mix(h, h0)
        gamma, beta, eta_k = self._time_film(loop_idx, n_loops, h_in.dtype)
        h_cond = h_in * (1.0 + gamma) + beta
        h_mid = self.rec.loop_local(h_cond, swa_mask=swa_mask, v0=v0)
        h_out = self.rec.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        step_w = self.rec.step_scale.astype(h_in.dtype) * mx.array(eta_k, dtype=h_in.dtype)
        h_next = h_in + step_w * (h_out - h_in)
        return h_next, h_out

    def _ckpt_step_rlt(self, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask, loop_idx: int, n_loops: int):
        def _inner(rec_p, tw1_p, tw2_p, h_i, h0_i, v0_i, ka, va, gm, lp, sm):
            self.rec.update(rec_p)
            self.rlt_time_w1.update(tw1_p)
            self.rlt_time_w2.update(tw2_p)
            return self._step_rlt_later(h_i, h0_i, v0_i, ka, va, gm, lp, sm, loop_idx, n_loops)
        return mx.checkpoint(_inner)(
            self.rec.trainable_parameters(), self.rlt_time_w1.trainable_parameters(),
            self.rlt_time_w2.trainable_parameters(), h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h0)

        g0, b0, eta0 = self._time_film(0, n_loops, h0.dtype)
        h_mid0 = self.rec.loop_local(h0 * (1.0 + g0) + b0, swa_mask=swa_mask, v0=v0)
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
        step_w0 = self.rec.step_scale.astype(h0.dtype) * mx.array(eta0, dtype=h0.dtype)
        h = h0 + step_w0 * (h_out0 - h0)
        h_r1 = h_out0  # Endpoint prediction at Loop 0 (RLT Eq. 3)
        h_r2 = None

        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h, h_out = self._ckpt_step_rlt(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask, loop_idx, n_loops)
            else:
                h, h_out = self._step_rlt_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask, loop_idx, n_loops)
            if loop_idx == 1:
                h_r2 = h_out  # Endpoint prediction at Loop 1

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops


# ======================================================================================
# LAB 33-C: FastHop-R3 — Global-Only Later Loops ("Local-Once, Global-Refined")
# ======================================================================================

class BReCV15CFastHopModel(BReCV14Model):
    """
    Lab 33-C: Attacks Active Compute & KV Memory directly without losing 3 global reasoning hops:
      - Loop 0 runs loop_local (SWA-128) -> builds Depth-2 Global-NoPE KV -> runs loop_global.
      - Loops 1..R-1 SKIP loop_local and run PARCAE + loop_global (SSMax-Sink + Canon-k4 + FFN) ONLY.
      - Drops 2 full SWA+FFN passes (-25% total FLOPs) & 2 SWA KV rings (~150 KB KV) at exact 7.04M params.
    """

    def _step_fasthop_later(self, h, h0, k_all, v_all, g_mask, log_pos):
        h_in = self.rec.contractive_mix(h, h0)
        h_out = self.rec.loop_global.forward_hoisted(h_in, k_all, v_all, g_mask, log_pos)
        return h_in + self.rec.step_scale.astype(h_in.dtype) * (h_out - h_in)

    def _ckpt_step_fasthop(self, h, h0, k_all, v_all, g_mask, log_pos):
        def _inner(rec_p, h_i, h0_i, ka, va, gm, lp):
            self.rec.update(rec_p)
            return self._step_fasthop_later(h_i, h0_i, ka, va, gm, lp)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h, h0, k_all, v_all, g_mask, log_pos)

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h0)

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
                h = self._ckpt_step_fasthop(h, h0, k_all, v_all, g_mask, log_pos)
            else:
                h = self._step_fasthop_later(h, h0, k_all, v_all, g_mask, log_pos)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops
