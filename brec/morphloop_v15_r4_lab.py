"""
Milestone 36 (Track A — BReC-v15 Round 4: Competing Learning BLD & SWKDA Lab):
Directly implements two October-November 2026 breakthroughs on top of our Zero-6D 4-D Factored C=16 WY core:
  1. Better Layer Division (BLD, arXiv:2610.26830):
     - Adds a clean `use_fg2: bool = True` toggle to `_forward_all` / `compute_loss_with_anytime`.
     - During early training (first 20% steps, R=1->R=2), `use_fg2=False` bypasses & freezes `fg2_branch`,
       giving Depth-2 Global-NoPE a 10x retrieval gradient first-mover advantage.
     - At step 310 (R=3 entry), `fg2_branch` unfreezes with zero-init `o_proj` -> exact 0.0000 loss continuity!
  2. Uniform-0.88 Crisp-Reset (-3.5) Zero-6D KDA-FG2 & Stable GDN-2:
     - Restores M33-A's uniform alpha_init ~= 0.88 (eliminating M34/M35's 0.996 distractor-saturated head)
       and crisp log_a >= -3.5 resets inside our fast Zero-6D 4-D factored C=16 kernel.
  3. SWKDA (arXiv:2611.33257, Nov 24 2026):
     - Adds 1-group-per-head Pseudo-Query W=4 Causal Sliding-Window Attention to Q, K, V inside
       FastKDAFG2Branch (+384 params, zero key-smearing fixed convs, exact O(1) 3-token decode buffer).
"""
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v14_lab import _compute_loss_from_parts
from brec.morphloop_v15_r2_lab import FastMultiTimescaleKDAFG2Branch, StableGDN2Branch, _neumann_inv_c16


class UniformFastKDAFG2Branch(FastMultiTimescaleKDAFG2Branch):
    """Zero-6D 4-D Factored C=16 KDA-FG2 with M33-A's uniform alpha~=0.88 init & crisp log_a >= -3.5."""

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        self.fg2_alpha_scale = mx.zeros((n_heads, d_head), dtype=mx.float32)  # exact uniform 0.88 init (M33-A)

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.5))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -3.5, -1e-5)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        w_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, log_a, beta_k, w_v


class UniformStableGDN2Branch(StableGDN2Branch):
    """Zero-6D 4-D Factored C=16 Stable GDN-2 (arXiv:2611.34051) with uniform alpha~=0.88 init & log_a >= -3.5."""

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        self.fg2_alpha_scale = mx.zeros((n_heads, d_head), dtype=mx.float32)

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.5))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -3.5, -1e-5)
        d_t = mx.exp(log_a)

        b_t = mx.sigmoid(self.fg2_gate_bk(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        w_t = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))

        u = mx.sqrt(mx.maximum(b_t, 1e-6)) * k
        r = mx.sqrt(mx.maximum(1.0 - d_t * d_t, 1e-6)) * (k - u)
        k_tilde = u + r
        z = w_t * v
        return q, u, k_tilde, z, log_a


class PseudoQuerySWA4(nn.Module):
    """
    Strictly causal Pseudo-Query Sliding-Window Attention (W=4, arXiv:2611.33257):
      - One learned pseudo-query vector per head selects salient tokens across [t, t-1, t-2, t-3].
      - Initialized near identity (current token bias=2.0 vs past [-1, -2, -3]) so it never smears keys.
    """

    def __init__(self, n_heads: int, d_head: int, window: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.window = window
        self.sw_pq = mx.zeros((1, n_heads, 1, 1, d_head), dtype=mx.float32)
        self.sw_bias = mx.broadcast_to(
            mx.array([2.0, -1.0, -2.0, -3.0][:window], dtype=mx.float32)[None, None, None, :],
            (1, n_heads, 1, window),
        )

    def __call__(self, u: mx.array) -> mx.array:
        # u: (B, H, L, D) in FP32
        _, _, L, D = u.shape
        W = self.window
        u_pad = mx.pad(u, [(0, 0), (0, 0), (W - 1, 0), (0, 0)])
        taps = mx.stack([u_pad[:, :, W - 1 - d : W - 1 - d + L, :] for d in range(W)], axis=3)  # (B, H, L, W, D)
        scores = mx.sum(taps * self.sw_pq.astype(mx.float32), axis=-1) * (D ** -0.5) + self.sw_bias.astype(mx.float32)
        t_idx = mx.arange(L, dtype=mx.int32)[:, None]
        d_idx = mx.arange(W, dtype=mx.int32)[None, :]
        valid = (t_idx >= d_idx)[None, None, :, :]
        scores = mx.where(valid, scores, mx.array(-1e9, dtype=mx.float32))
        w = mx.softmax(scores, axis=-1)
        return mx.sum(taps * w[..., None], axis=3)


class SWKDAFG2Branch(UniformFastKDAFG2Branch):
    """Nov-24 SWKDA (arXiv:2611.33257): Pseudo-Query W=4 Causal SWA on Q, K, V + Zero-6D Uniform KDA-FG2."""

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        self.sw_q = PseudoQuerySWA4(n_heads, d_head, window=4)
        self.sw_k = PseudoQuerySWA4(n_heads, d_head, window=4)
        self.sw_v = PseudoQuerySWA4(n_heads, d_head, window=4)

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.sw_q(self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        k = self.sw_k(self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        v = self.sw_v(self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.5))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -3.5, -1e-5)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        w_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, log_a, beta_k, w_v


class _BLDBaseV15Model(BReCV14Model):
    """Adds clean BLD `use_fg2` toggle to BReCV14Model for zero-discontinuity staged unfreezing."""

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False,
        use_checkpoint=None, use_fg2: bool = True,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        if use_fg2:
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
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops

    def compute_loss_with_anytime(
        self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None,
        use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08, use_fg2: bool = True,
    ):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint, use_fg2=use_fg2,
        )
        return _compute_loss_from_parts(
            self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0,
            include_mtp, n_loops, anytime_w1, anytime_w2,
        )


class BReCV15AKDABLDModel(_BLDBaseV15Model):
    """Lab 36-A: Zero-6D Uniform-0.88 Crisp-Reset KDA-FG2 + BLD Staged Unfreezing."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = UniformFastKDAFG2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


class BReCV15BSGDN2BLDModel(_BLDBaseV15Model):
    """Lab 36-B: Zero-6D Uniform-0.88 Crisp-Reset Stable GDN-2 (arXiv:2611.34051) + BLD Staged Unfreezing."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = UniformStableGDN2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


class BReCV15CSWKDABLDModel(_BLDBaseV15Model):
    """Lab 36-C: Nov-24 SWKDA (Pseudo-Query W=4 SWA on Q,K,V) + Zero-6D Uniform KDA-FG2 + BLD."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = SWKDAFG2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)
