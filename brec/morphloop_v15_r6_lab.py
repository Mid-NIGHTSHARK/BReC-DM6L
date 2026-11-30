"""
Milestone 38 (Track A — BReC-v15 Round 6: Groupwise ARLoop & LT2 Looped-KDA Lab):
Builds directly on our Milestone 37 champion (Zero-6D Uniform KDA + Scalar beta_v, 7.09M, 88.5K B/s):
  - Lab 38-A (BReCV15AGARLoopReplaceModel):
      Replaces PARCAE with Groupwise Attention Residuals over Depth (ARLoop, arXiv:2611.05234 +
      Kimi AttnRes, arXiv:2603.15031) using G=8 independent channel-group pseudo-queries over
      [h_pre, h_kda, z_1, ..., z_r] with RMSNorm keys and ZERO exponential decay (-0.15M params -> 6.94M).
  - Lab 38-B (BReCV15BGARLoopCodaModel):
      Keeps PARCAE intact inside the recurrent loops and adds a Groupwise ARLoop (G=8) multi-depth
      readout right before Coda over [h_pre, h_kda, z_1, ..., z_R] (+1.5K params, 0 KB KV).
  - Lab 38-C (BReCV15CLT2LoopKDAModel):
      True LT2 Linear-Time Looped Hybrid (arXiv:2605.20670v2): removes the standalone Prelude
      fg2_branch and replaces loop_local's SWA-128 attention with a weight-tied 6-head KDA
      (inner=192, scalar beta_v) inside the R=3 loop — 8 blocks instead of 9, ~6.82M params,
      ~120 KB smaller 8K KV, and 3 iterative hops of associative state + Global-NoPE attention!
"""
from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v13_lab import CausalCanonK4, NoPEGlobalSSMaxSinkCanonBlock
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v14_lab import _compute_loss_from_parts
from brec.morphloop_v15_r5_lab import BReCV15BKDAScalarWVModel, UniformKDAScalarWVBranch


# ======================================================================================
# SHARED MODULE: Groupwise Attention Residuals over Depth (ARLoop, G=8 Groups)
# ======================================================================================

class GroupwiseDepthAttnRes(nn.Module):
    """
    Groupwise Block Attention Residuals (ARLoop / AttnRes, G=8 independent channel groups):
      - Given K depth states stacked as V of shape (B, L, K, D), computes RMSNorm(V) keys
        and attends over the K depth sources independently per channel group g in 0..G-1.
      - Zero exponential decay: early anchors (h_pre, h_kda) remain directly addressable at
        full fidelity for every loop step and Coda.
      - Safe for R=1..4+ extrapolation: clamps stage_idx to n_stages-1 so deeper test-time
        loops reuse the trained late-loop routing query rather than an untrained vector.
    """

    def __init__(self, d_model: int, n_groups: int = 8, n_stages: int = 3):
        super().__init__()
        assert d_model % n_groups == 0
        self.d_model = d_model
        self.n_groups = n_groups
        self.d_g = d_model // n_groups
        self.n_stages = n_stages

        self.key_norm = nn.RMSNorm(d_model)
        # Zero-init queries + mild +1.0 recency bias on the latest source for clean Step-0 residual flow
        self.arloop_q = mx.zeros((n_stages, n_groups, self.d_g), dtype=mx.float32)
        self.arloop_latest_bias = mx.ones((n_groups,), dtype=mx.float32)

    def forward_stack(self, src_stack: mx.array, stage_idx: int) -> mx.array:
        # src_stack: (B, L, K, D)
        B, L, K, D = src_stack.shape
        G, Dg = self.n_groups, self.d_g
        idx = min(int(stage_idx), self.n_stages - 1)

        k_norm = self.key_norm(src_stack).reshape(B, L, K, G, Dg).astype(mx.float32)
        q = self.arloop_q[idx].astype(mx.float32)[None, None, None, :, :]        # (1, 1, 1, G, Dg)
        scores = mx.sum(k_norm * q, axis=-1) * (Dg ** -0.5)                      # (B, L, K, G)

        is_last = (mx.arange(K, dtype=mx.int32) == (K - 1))[None, None, :, None]
        scores = scores + mx.where(is_last, self.arloop_latest_bias.astype(mx.float32)[None, None, None, :], 0.0)

        w = mx.softmax(scores, axis=2).astype(src_stack.dtype)                   # (B, L, K, G)
        v = src_stack.reshape(B, L, K, G, Dg)
        return mx.sum(v * w[..., None], axis=2).reshape(B, L, D)

    def __call__(self, sources: List[mx.array], stage_idx: int) -> mx.array:
        return self.forward_stack(mx.stack(sources, axis=2), stage_idx)


# ======================================================================================
# LAB 38-A: Groupwise ARLoop Replacing PARCAE on M37-B (Zero-6D KDA + Scalar beta_v)
# ======================================================================================

class RecurrentCoreGARLoop(nn.Module):
    """Replaces PARCAE (saves -0.15M inj_proj params) with Groupwise ARLoop (G=8) depth routing."""

    def __init__(self, cfg: MorphLoopV14Config, n_groups: int = 8):
        super().__init__()
        r_scale = 1.0 / float(max(1, cfg.n_loops))
        from brec.morphloop_v13_lab import MorphLoopCanonVResBlock
        self.loop_local = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, resid_scale=r_scale, use_v_res=True,
        )
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        # Stage 0 -> Loop 1 input, Stage 1 -> Loop 2+ input, Stage 2 -> Coda readout
        self.depth_res = GroupwiseDepthAttnRes(cfg.d_model, n_groups=n_groups, n_stages=3)
        self.step_scale = mx.ones((1,), dtype=mx.float32)

    def step_later_garloop(
        self, src_stack: mx.array, v0: mx.array,
        k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array, swa_mask: mx.array,
        stage_idx: int,
    ) -> mx.array:
        h_in = self.depth_res.forward_stack(src_stack, stage_idx)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        return h_in + self.step_scale.astype(h_in.dtype) * (h_out - h_in)


class BReCV15AGARLoopReplaceModel(BReCV15BKDAScalarWVModel):
    """Lab 38-A: M37-B (KDA + Scalar beta_v) with Groupwise ARLoop (G=8) replacing PARCAE (6.94M)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, n_groups: int = 8):
        super().__init__(cfg, vocab_bytes_np)
        self.rec = RecurrentCoreGARLoop(cfg, n_groups=n_groups)
        assert_no_zero_dim_params(self)

    def _ckpt_step_garloop(self, src_stack, v0, k_all, v_all, g_mask, log_pos, swa_mask, stage_idx: int):
        def _inner(rec_p, st, v0_i, ka, va, gm, lp, sm):
            self.rec.update(rec_p)
            return self.rec.step_later_garloop(st, v0_i, ka, va, gm, lp, sm, stage_idx)
        return mx.checkpoint(_inner)(
            self.rec.trainable_parameters(), src_stack, v0, k_all, v_all, g_mask, log_pos, swa_mask
        )

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False,
        use_checkpoint=None, use_fg2: bool = True,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h_pre, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h_pre) if use_fg2 else h_pre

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
        sources = [h_pre, h0, z1]
        h_r1 = self.rec.depth_res(sources, stage_idx=2)
        h_r2 = None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            st_idx = min(loop_idx - 1, 1)
            src_stack = mx.stack(sources, axis=2)
            if do_ckpt:
                z_next = self._ckpt_step_garloop(src_stack, v0, k_all, v_all, g_mask, log_pos, swa_mask, st_idx)
            else:
                z_next = self.rec.step_later_garloop(src_stack, v0, k_all, v_all, g_mask, log_pos, swa_mask, st_idx)
            sources.append(z_next)
            if loop_idx == 1:
                h_r2 = self.rec.depth_res(sources, stage_idx=2)

        h_read = self.rec.depth_res(sources, stage_idx=2)
        h_final = self.core_norm(self.coda(h_read, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops


# ======================================================================================
# LAB 38-B: PARCAE + Groupwise ARLoop Multi-Depth Readout Before Coda (+1.5K params)
# ======================================================================================

class BReCV15BGARLoopCodaModel(BReCV15BKDAScalarWVModel):
    """Lab 38-B: Keeps PARCAE intact inside loops + adds Groupwise ARLoop (G=8) Coda readout over [h_pre, h_kda, z_1..z_R]."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, n_groups: int = 8):
        super().__init__(cfg, vocab_bytes_np)
        self.coda_arloop = GroupwiseDepthAttnRes(cfg.d_model, n_groups=n_groups, n_stages=1)
        assert_no_zero_dim_params(self)

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False,
        use_checkpoint=None, use_fg2: bool = True,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h_pre, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h_pre) if use_fg2 else h_pre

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
        sources = [h_pre, h0, h]
        h_r1 = self.coda_arloop(sources, stage_idx=0)
        h_r2 = None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            sources.append(h)
            if loop_idx == 1:
                h_r2 = self.coda_arloop(sources, stage_idx=0)

        h_read = self.coda_arloop(sources, stage_idx=0)
        h_final = self.core_norm(self.coda(h_read, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops


# ======================================================================================
# LAB 38-C: LT2 Linear-Time Looped Hybrid (Weight-Tied 6-Head KDA Inside the R=3 Loop!)
# ======================================================================================

class _ReLU2FFN(nn.Module):
    """Exact 2-matrix ReLU^2 MLP matching MorphLoopBlock / MorphLoopCanonVResBlock."""

    def __init__(self, d_model: int, d_ffn: int, resid_scale: float = 1.0):
        super().__init__()
        self.w_up = nn.Linear(d_model, d_ffn, bias=False)
        self.w_down = nn.Linear(d_ffn, d_model, bias=False)
        self.resid_scale = float(resid_scale)

    def __call__(self, x: mx.array) -> mx.array:
        a = nn.relu(self.w_up(x))
        return self.w_down(a * a) * self.resid_scale


class LoopKDACanonBlock(nn.Module):
    """
    LT2 Looped KDA Block replacing loop_local's SWA-128 attention:
      x = x + resid_scale * KDA(Canon-k4(RMSNorm(x)))
      x = x + resid_scale * SwiGLU(Canon-k4(RMSNorm(x)))
    Uses 6 heads x d=32 (inner=192) Zero-6D Uniform KDA + Scalar beta_v (24 KB state/loop vs 64 KB SWA ring).
    """

    def __init__(self, d_model: int, d_ffn: int, n_heads: int = 6, d_head: int = 32, resid_scale: float = 1.0):
        super().__init__()
        self.resid_scale = float(resid_scale)
        self.norm1 = nn.RMSNorm(d_model)
        self.canon_a = CausalCanonK4(d_model)
        self.kda = UniformKDAScalarWVBranch(d_model, n_heads=n_heads, d_head=d_head, chunk_size=16)
        # Main block mixer uses standard small init (not zero-init) with 1/R resid_scale
        self.kda.o_proj = nn.Linear(n_heads * d_head, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.canon_c = CausalCanonK4(d_model)
        self.ffn = _ReLU2FFN(d_model, d_ffn, resid_scale=resid_scale)

    def _kda_delta(self, h: mx.array) -> mx.array:
        # UniformKDAScalarWVBranch returns h + o_proj(out_norm(o_all)); extract pure residual delta
        return self.kda(h) - h

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        h = self.canon_a(self.norm1(x))
        delta = self.kda.forward_recurrent_ref(h) - h
        x = x + self.resid_scale * delta
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return x

    def __call__(self, x: mx.array) -> mx.array:
        h = self.canon_a(self.norm1(x))
        x = x + self.resid_scale * self._kda_delta(h)
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        return x


class RecurrentCoreLT2KDA(nn.Module):
    """LT2 Looped Hybrid Core: PARCAE + Weight-Tied KDA (3 associative hops!) + Depth-2 Global-NoPE."""

    def __init__(self, cfg: MorphLoopV14Config, kda_heads: int = 6, kda_d_head: int = 32):
        super().__init__()
        r_scale = 1.0 / float(max(1, cfg.n_loops))
        self.loop_kda = LoopKDACanonBlock(cfg.d_model, cfg.d_ffn, n_heads=kda_heads, d_head=kda_d_head, resid_scale=r_scale)
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.decay_logit = mx.ones((cfg.d_model,), dtype=mx.float32)
        self.dt_logit = -mx.ones((cfg.d_model,), dtype=mx.float32)
        self.step_scale = mx.ones((1,), dtype=mx.float32)

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(h.dtype)
        dt = mx.sigmoid(self.dt_logit).astype(h.dtype)
        return decay * h + dt * self.inj_proj(self.inj_norm(h0))

    def step_later_hoisted(
        self, h: mx.array, h0: mx.array,
        k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_kda(h_in)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class BReCV15CLT2LoopKDAModel(BReCV14Model):
    """
    Lab 38-C: True LT2 Linear-Time Looped Hybrid (arXiv:2605.20670v2):
      Prelude (SWA-128) -> R=3 x [PARCAE + Weight-Tied 6-Head KDA + Depth-2 Global-NoPE] -> Coda (SWA-128).
      Removes standalone Prelude fg2_branch (8 blocks total, ~6.83M params, ~120 KB smaller KV @ 8K).
    """

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, kda_heads: int = 6, kda_d_head: int = 32):
        super().__init__(cfg, vocab_bytes_np)
        delattr(self, "fg2_branch")
        self.rec = RecurrentCoreLT2KDA(cfg, kda_heads=kda_heads, kda_d_head=kda_d_head)
        assert_no_zero_dim_params(self)

    def _ckpt_step_lt2(self, h, h0, k_all, v_all, g_mask, log_pos):
        def _inner(rec_p, h_i, h0_i, ka, va, gm, lp):
            self.rec.update(rec_p)
            return self.rec.step_later_hoisted(h_i, h0_i, ka, va, gm, lp)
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

        # Hop 0 KDA feeds directly into Depth-2 Global-NoPE KV!
        h_mid0 = self.rec.loop_kda(h0)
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
                h = self._ckpt_step_lt2(h, h0, k_all, v_all, g_mask, log_pos)
            else:
                h = self.rec.step_later_hoisted(h, h0, k_all, v_all, g_mask, log_pos)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops
