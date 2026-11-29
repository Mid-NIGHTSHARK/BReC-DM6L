"""
MorphLoopV13AnytimeModel: Zero-Extra-Parameter Subclass of MorphLoopV13Model.
  - 100% weight-compatible with MorphLoopV13Model and StaticV13Engine.
  - Adds optional 1-sequence gentle anytime CE supervision (0.04 on R=1, 0.08 on R=2, zero halt_head)
    directly inside the single forward pass (<1% extra compute) to keep Fused R=2 sharp and stabilize
    multi-step algorithmic state tracking across Loops 1-3.
"""
import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from brec.morphloop import make_swa_mask
from brec.morphloop_v13 import MorphLoopV13Model


class MorphLoopV13AnytimeModel(MorphLoopV13Model):
    """Exact MorphLoopV13Model with optional 1-sequence gentle anytime CE supervision (no extra params)."""

    def compute_loss_with_anytime(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
        anytime_w1: float = 0.04,
        anytime_w2: float = 0.08,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        B, L = token_ids.shape
        e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)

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
        h_after_r1 = h
        h_after_r2 = None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for loop_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_after_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))

        targets = token_ids[:, 1:]
        ce_ntp = nn.losses.cross_entropy(h_final[:, :-1, :] @ e_eff.T, targets, reduction="none").astype(mx.float32)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = mx.sum(ce_ntp) / (n_bytes * math.log(2.0))

        # Single-Pass Soft-MTP (K=1)
        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if L > shift:
                    total_loss = total_loss + per_w * nn.losses.cross_entropy(
                        head(h_final[:, :-shift, :]) @ e_eff.T, token_ids[:, shift:], reduction="mean"
                    ).astype(mx.float32)

        # Gentle 1-sequence anytime CE (zero halt_head, <1% extra FLOPs)
        if n_loops >= 2 and anytime_w1 > 0.0:
            h1_out = self.core_norm(self.coda(h_after_r1[:1], swa_mask=swa_mask, v0=v0[:1]))
            ce_r1 = nn.losses.cross_entropy(h1_out[:, :-1, :] @ e_eff.T, targets[:1], reduction="mean").astype(mx.float32)
            total_loss = total_loss + float(anytime_w1) * ce_r1
        if n_loops >= 3 and h_after_r2 is not None and anytime_w2 > 0.0:
            h2_out = self.core_norm(self.coda(h_after_r2[:1], swa_mask=swa_mask, v0=v0[:1]))
            ce_r2 = nn.losses.cross_entropy(h2_out[:, :-1, :] @ e_eff.T, targets[:1], reduction="mean").astype(mx.float32)
            total_loss = total_loss + float(anytime_w2) * ce_r2

        return total_loss, exact_bpb, n_bytes
