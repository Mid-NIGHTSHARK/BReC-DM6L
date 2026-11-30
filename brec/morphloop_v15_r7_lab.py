"""
Milestone 39 (Track A — BReC-v15 Round 7 Final 2-Way Surgical Polish Lab):
Builds directly on our M37-B Pareto anchor (Zero-6D Uniform KDA + Scalar beta_v, 7.09M, 88.5K B/s):
  - Lab 39-A (BReCV15AGatedARLoopCodaModel):
      Fixes Lab 38-B's Step-0 dilution bug (arloop_latest_bias=1.0 gave z_3 only 40% weight)
      via a per-channel convex residual gate alpha = sigmoid(arloop_gate_logit) initialized at -3.0
      (alpha_0 ~= 0.047 -> 95.3% pure h_R at Step 0 + live Step-0 gradients into Groupwise ARLoop).
      Allows syntax channels to stay pure h_R while reasoning channels read [h_pre, h_kda, z_1..z_{R-1}].
  - Lab 39-B (BReCV15BKDA6HeadModel):
      Isolates scaling Prelude M37-B KDA from 4 -> 6 heads (192-dim associative state, 24 KB FP32
      state matrix vs 16 KB, +0.12M params -> 7.21M) with zero other changes.
"""
from typing import List

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v15_r5_lab import BReCV15BKDAScalarWVModel, UniformKDAScalarWVBranch
from brec.morphloop_v15_r6_lab import GroupwiseDepthAttnRes


class BReCV15AGatedARLoopCodaModel(BReCV15BKDAScalarWVModel):
    """Lab 39-A: M37-B + Per-Channel Convex Gated ARLoop Coda Readout (alpha_0 ~= 0.047, +1.9K params)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, n_groups: int = 8):
        super().__init__(cfg, vocab_bytes_np)
        self.coda_arloop = GroupwiseDepthAttnRes(cfg.d_model, n_groups=n_groups, n_stages=1)
        # Per-channel convex gate: sigmoid(-3.0) ~= 0.047 -> 95.3% pure h_R at Step 0 (zero dilution!)
        self.arloop_gate_logit = mx.full((cfg.d_model,), -3.0, dtype=mx.float32)
        assert_no_zero_dim_params(self)

    def _mix_coda_readout(self, h_cur: mx.array, prior_sources: List[mx.array]) -> mx.array:
        h_prior = self.coda_arloop(prior_sources, stage_idx=0)
        alpha = mx.sigmoid(self.arloop_gate_logit.astype(mx.float32))[None, None, :].astype(h_cur.dtype)
        return (1.0 - alpha) * h_cur + alpha * h_prior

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

        prior_sources = [h_pre, h0]
        h_r1 = self._mix_coda_readout(h, prior_sources)
        h_r2 = None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        h_read = h_r1
        for loop_idx in range(1, n_loops):
            prior_sources.append(h)
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            h_read = self._mix_coda_readout(h, prior_sources)
            if loop_idx == 1:
                h_r2 = h_read

        h_final = self.core_norm(self.coda(h_read, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops


class BReCV15BKDA6HeadModel(BReCV15BKDAScalarWVModel):
    """Lab 39-B: Exact M37-B with 6-Head Prelude KDA (192-dim associative state, 24 KB FP32 state)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, kda_heads: int = 6):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = UniformKDAScalarWVBranch(
            cfg.d_model, n_heads=kda_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)
