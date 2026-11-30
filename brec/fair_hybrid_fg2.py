"""
Milestone 43 Job A — Clean Dual-Memory Attribution Control (brec/fair_hybrid_fg2.py):
Adds ONLY Prelude FG2-GDN+ (exact DecoupledFG2DeltaBranchV14, +0.20M params, 16 KB FP32 state)
to our non-looped 11.24M B0-Fair-Hybrid-11M untied twin (with mx.checkpoint on fg2_branch).
Decisively isolates whether BReC-v14's +8.0% Clean Algo ID lead over untied 11M comes from
Prelude FG2-GDN+ or from weight-tied PARCAE recurrence (R=3).
"""
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    FairHybridConfig,
    FairHybridDenseModel,
    StaticFairHybridEngine,
    make_fair_hybrid_11m_config,
)
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import DecoupledFG2DeltaBranchV14


def make_fair_hybrid_11m_fg2_config(seq_len: int = 736) -> FairHybridConfig:
    cfg = make_fair_hybrid_11m_config(seq_len=seq_len)
    cfg.name = "b0-fair-hybrid-11m-fg2"
    return cfg


class FairHybridFG2DenseModel(FairHybridDenseModel):
    """Non-looped 8L FairHybridDenseModel + Prelude FG2-GDN+ (checkpointed for low RAM)."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
    ):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = DecoupledFG2DeltaBranchV14(
            cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size
        )
        assert_no_zero_dim_params(self)

    def _ckpt_fg2(self, h: mx.array) -> mx.array:
        def _inner(fg2_p, h_i):
            self.fg2_branch.update(fg2_p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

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

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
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
            h = self._ckpt_pair(self.global_2, self.local_3, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            h = self._ckpt_pair(self.global_4, self.local_5, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            h = self._ckpt_pair(self.global_6, self.local_7, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
        else:
            h = self.local_3(self.global_2(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
            h = self.local_5(self.global_4(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
            h = self.local_7(self.global_6(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)

        return self.core_norm(h), e_eff


class StaticFairHybridFG2Engine(StaticFairHybridEngine):
    """Compiled sync-free Metal static-KV/ring/Canon/FG2 decode engine for FairHybridFG2DenseModel."""

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        w_idx = self._w_idx
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model

        def _local_step(block, x, rk, rv, pos_arr, b_ca, b_cc, v0=None):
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
            out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=block.scale, mask=g_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            x = x + block.ffn(hc)
            return x, n_ca, n_cc

        def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s):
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
            h, rk3, rv3, b6, b7, _ = _local_step(m.local_3, h, rk_s[2], rv_s[2], pos_arr, cbuf[6], cbuf[7], v0=v0)
            h, b8, b9 = _global_step(m.global_4, h, glb_k, glb_v, g_mask, pos_arr, cbuf[8], cbuf[9])
            h, rk5, rv5, b10, b11, _ = _local_step(m.local_5, h, rk_s[3], rv_s[3], pos_arr, cbuf[10], cbuf[11], v0=v0)
            h, b12, b13 = _global_step(m.global_6, h, glb_k, glb_v, g_mask, pos_arr, cbuf[12], cbuf[13])
            h, rk7, rv7, b14, b15, _ = _local_step(m.local_7, h, rk_s[4], rv_s[4], pos_arr, cbuf[14], cbuf[15], v0=v0)

            logits = (m.core_norm(h) @ e_eff.T)[0, 0]
            new_rks = mx.stack([rk0, rk1, rk3, rk5, rk7], axis=0)
            new_rvs = mx.stack([rv0, rv1, rv3, rv5, rv7], axis=0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15], axis=0)
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s

        self.c_step = mx.compile(step_fn)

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
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)
        h, b12, b13 = self._prefill_global(m.global_6, h, k_all, v_all, g_mask, log_pos)
        h, rk7, rv7, b14, b15, _ = self._prefill_local(m.local_7, h, swa_mask, v0=v0)

        logits = m.core_norm(h) @ self.e_eff.T
        return logits, {
            "rk_s": mx.stack([rk0, rk1, rk3, rk5, rk7], axis=0),
            "rv_s": mx.stack([rv0, rv1, rv3, rv5, rv7], axis=0),
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15], axis=0),
            "fg2_s": fg2_s,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        logits, state["rk_s"], state["rv_s"], state["glb_k"], state["glb_v"], state["cbuf"], state["fg2_s"] = self.c_step(
            tok_arr, pos_arr, state["rk_s"], state["rv_s"], state["glb_k"], state["glb_v"], state["cbuf"], state["fg2_s"]
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        base_kb = super().live_kv_fp16_kb(active_len, n_loops=n_loops)
        fg2_kb = (self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4) / 1024.0
        return round(base_kb + fg2_kb, 2)
