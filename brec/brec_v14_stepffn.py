"""
Milestone 43 Job B — Step-Specialized FFN-Adapter BReC-v14 (brec/brec_v14_stepffn.py):
Directly targets the Milestone 42 discovery:
  - Weight-tied Attention + PARCAE + FG2-GDN+ delivers +8.0% Clean Algo ID & +14% 8K decode speed
    over untied 11.24M, but 100%-tied FFNs lose -0.023/-0.029 BPB on syntax/prose compression.
  - Solution: Keep Attention, Canon-k4, PARCAE, and FG2-GDN+ 100% weight-tied, and add lightweight
    step-specialized rank-128 ReLU^2 residual FFN adapters (zero-init w_down) for each loop r in {0,1,2}
    (+0.59M params -> 7.63M total, still 32% smaller than 11.24M untied, ZERO extra KV cache).
  - Also wraps fg2_branch in mx.checkpoint during training to cut peak AMP RAM (~2.17 GB -> ~1.85 GB).
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model, StaticBReCV14Engine
from brec.morphloop import make_swa_mask
from brec.morphloop_v13 import _global_step_v13, _swa_ring_step_v13
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config


@dataclass
class BReCV14StepFFNConfig(MorphLoopV14Config):
    name: str = "brec-v14-stepffn-7.6m"
    step_ffn_rank: int = 128
    n_step_adapters: int = 3


def make_v14_stepffn_7m_config(seq_len: int = 736) -> BReCV14StepFFNConfig:
    return BReCV14StepFFNConfig(
        name="brec-v14-stepffn-7.6m",
        seq_len=seq_len,
        step_ffn_rank=128,
        n_step_adapters=3,
    )


class StepFFNAdapter(nn.Module):
    """Lightweight depth-specialized ReLU^2 residual FFN adapter (zero-init w_down -> exact Step-0 identity)."""

    def __init__(self, d_model: int, rank: int = 128):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_up = nn.Linear(d_model, rank, bias=False)
        self.w_down = nn.Linear(rank, d_model, bias=False)
        self.w_down.weight = mx.zeros((d_model, rank), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.relu(self.w_up(self.norm(x)))
        return self.w_down(h * h)


class BReCV14StepFFNModel(BReCV14Model):
    """BReC-v14 + Step-Specialized Rank-128 FFN Adapters per loop depth + Checkpointed FG2-GDN+."""

    def __init__(self, cfg: BReCV14StepFFNConfig, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.n_step_adapters = int(cfg.n_step_adapters)
        self.step_ffn_local = [StepFFNAdapter(cfg.d_model, rank=cfg.step_ffn_rank) for _ in range(self.n_step_adapters)]
        self.step_ffn_global = [StepFFNAdapter(cfg.d_model, rank=cfg.step_ffn_rank) for _ in range(self.n_step_adapters)]
        assert_no_zero_dim_params(self)

    def _ckpt_fg2(self, h: mx.array) -> mx.array:
        def _inner(fg2_p, h_i):
            self.fg2_branch.update(fg2_p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

    def _step_later_adapted(self, a_idx: int, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask) -> mx.array:
        h_in = self.rec.contractive_mix(h, h0)
        h_mid = self.rec.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_mid = h_mid + self.step_ffn_local[a_idx](h_mid)
        h_out = self.rec.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        h_out = h_out + self.step_ffn_global[a_idx](h_out)
        return h_in + self.rec.step_scale.astype(h.dtype) * (h_out - h_in)

    def _ckpt_step_later_adapted(self, a_idx: int, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask) -> mx.array:
        ad_loc = self.step_ffn_local[a_idx]
        ad_glb = self.step_ffn_global[a_idx]

        def _inner(rec_p, loc_p, glb_p, h_i, h0_i, v0_i, ka, va, gm, lp, sm):
            self.rec.update(rec_p)
            ad_loc.update(loc_p)
            ad_glb.update(glb_p)
            h_in = self.rec.contractive_mix(h_i, h0_i)
            h_mid = self.rec.loop_local(h_in, swa_mask=sm, v0=v0_i)
            h_mid = h_mid + ad_loc(h_mid)
            h_out = self.rec.loop_global.forward_hoisted(h_mid, ka, va, gm, lp)
            h_out = h_out + ad_glb(h_out)
            return h_in + self.rec.step_scale.astype(h_i.dtype) * (h_out - h_in)

        return mx.checkpoint(_inner)(
            self.rec.trainable_parameters(),
            ad_loc.trainable_parameters(),
            ad_glb.trainable_parameters(),
            h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self._ckpt_fg2(h0) if do_ckpt else self.fg2_branch(h0)

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        h_mid0 = h_mid0 + self.step_ffn_local[0](h_mid0)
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
        h_out0 = h_out0 + self.step_ffn_global[0](h_out0)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        h_r1, h_r2 = h, None

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        for loop_idx in range(1, n_loops):
            a_idx = min(loop_idx, self.n_step_adapters - 1)
            if do_ckpt:
                h = self._ckpt_step_later_adapted(a_idx, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self._step_later_adapted(a_idx, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            if loop_idx == 1:
                h_r2 = h

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask, v0=v0))
        return h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops


class StaticBReCV14StepFFNEngine(StaticBReCV14Engine):
    """Compiled sync-free Fused R=2 & Fused R=3 Metal Engine for BReCV14StepFFNModel."""

    def _compile_kernels(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        base = self.base
        w_idx = self._w_idx
        g_idx = self._g_idx
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        def _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr):
            hn = m.global_kv_norm(h_mid0)
            gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3))
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)
            lam = mx.sigmoid(m.global_v_res_logit).astype(gv.dtype)
            gv = (1.0 - lam) * gv + lam * v0

            slot_pos = pos_arr + 1
            is_g = (g_idx == slot_pos)[None, None, :, None]
            new_gk = mx.where(is_g, gk, glb_k)
            new_gv = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=h_mid0.dtype)
            neg = mx.array(-1e9, dtype=h_mid0.dtype)
            g_mask = mx.where(g_idx <= slot_pos, zero, neg)[None, None, None, :]
            return new_gk, new_gv, g_mask

        def _run_later_adapted(a_idx, h, h0, v0, glb_k, glb_v, g_mask, loc_k, loc_v, pos_arr, b_lca, b_lcc, b_gca, b_gcc):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, new_lk, new_lv, n_lca, n_lcc, _ = _swa_ring_step_v13(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base, b_lca, b_lcc, v0=v0
            )
            h_mid = h_mid + m.step_ffn_local[a_idx](h_mid)
            h_out, n_gca, n_gcc = _global_step_v13(
                m.rec.loop_global, h_mid, glb_k, glb_v, g_mask, pos_arr, b_gca, b_gcc
            )
            h_out = h_out + m.step_ffn_global[a_idx](h_out)
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv, n_lca, n_lcc, n_gca, n_gcc

        def fused_r2(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, cbuf, fg2_s):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h0, fg2_s = m.fg2_branch.step_one(h0, fg2_s)

            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            h_mid0 = h_mid0 + m.step_ffn_local[0](h_mid0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h_out0 = h_out0 + m.step_ffn_global[0](h_out0)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later_adapted(
                1, h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9]
            )
            hc, coda_k, coda_v, b10, b11, _ = _swa_ring_step_v13(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[10], cbuf[11], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, new_cbuf, fg2_s

        def fused_r3(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, cbuf, fg2_s):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h0, fg2_s = m.fg2_branch.step_one(h0, fg2_s)

            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            h_mid0 = h_mid0 + m.step_ffn_local[0](h_mid0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h_out0 = h_out0 + m.step_ffn_global[0](h_out0)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later_adapted(
                1, h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9]
            )
            h3, loc2_k, loc2_v, b10, b11, b12, b13 = _run_later_adapted(
                2, h2, h0, v0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr, cbuf[10], cbuf[11], cbuf[12], cbuf[13]
            )
            hc, coda_k, coda_v, b14, b15, _ = _swa_ring_step_v13(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[14], cbuf[15], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, new_cbuf, fg2_s

        self.c_fused_r2 = mx.compile(fused_r2)
        self.c_fused_r3 = mx.compile(fused_r3)

    def prefill(self, token_ids: mx.array, n_loops: int = 3) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds global_cap {self.cap}"
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)
        h0, pre_k, pre_v, p_ca, p_cc, v0 = self._prefill_local_block(m.prelude, x, swa_mask, v0=None)
        cbufs = [p_ca, p_cc]

        h0, fg2_s = m.fg2_branch.forward_with_state(h0)
        h_mid0, lk0, lv0, l0_ca, l0_cc, _ = self._prefill_local_block(m.rec.loop_local, h0, swa_mask, v0=v0)
        h_mid0 = h_mid0 + m.step_ffn_local[0](h_mid0)
        cbufs.extend([l0_ca, l0_cc])

        gk_t, gv_t = m._build_global_kv_nope(h_mid0, v0)
        lg = m.rec.loop_global
        glb_k = mx.zeros((1, n_kv, self.cap + 1, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap + 1, d_head), dtype=gv_t.dtype)
        glb_k[:, :, 0:1, :] = lg.sink_k.astype(gk_t.dtype)
        glb_v[:, :, 0:1, :] = lg.sink_v.astype(gv_t.dtype)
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

        h_out0, g0_ca, g0_cc = self._prefill_global_block(lg, h_mid0, k_all, v_all, g_mask, log_pos)
        h_out0 = h_out0 + m.step_ffn_global[0](h_out0)
        cbufs.extend([g0_ca, g0_cc])
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v = [lk0], [lv0]
        for loop_idx in range(1, n_loops):
            a_idx = min(loop_idx, m.n_step_adapters - 1)
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, lkr, lvr, lca, lcc, _ = self._prefill_local_block(m.rec.loop_local, h_in, swa_mask, v0=v0)
            h_mid = h_mid + m.step_ffn_local[a_idx](h_mid)
            loc_k.append(lkr)
            loc_v.append(lvr)
            cbufs.extend([lca, lcc])
            h_out, gca, gcc = self._prefill_global_block(lg, h_mid, k_all, v_all, g_mask, log_pos)
            h_out = h_out + m.step_ffn_global[a_idx](h_out)
            cbufs.extend([gca, gcc])
            h = h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in)

        hc, coda_k, coda_v, c_ca, c_cc, _ = self._prefill_local_block(m.coda, h, swa_mask, v0=v0)
        cbufs.extend([c_ca, c_cc])
        return m.core_norm(hc) @ self.e_eff.T, {
            "pre_k": pre_k, "pre_v": pre_v,
            "glb_k": glb_k, "glb_v": glb_v,
            "loc_k": loc_k, "loc_v": loc_v,
            "coda_k": coda_k, "coda_v": coda_v,
            "cbuf": mx.stack(cbufs, axis=0),
            "fg2_s": fg2_s,
            "offset": T, "n_loops": n_loops,
        }
