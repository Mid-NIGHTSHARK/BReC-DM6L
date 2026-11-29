"""
BReC-v14 Production Architecture (Dual-Memory PARCAE + Prelude FG2-GDN+ + Compiled StaticBReCV14Engine):
  Promoted from Milestone 30B/31 isolated ablations:
    1. Dual-Memory Synergy:
       - Pillar 1 (Associative State): Exact chunkwise-WY (C=32) Decoupled Gated Delta Rule
         (FG2-GDN+) after Prelude -> persistent 16 KB (7M) / 24 KB (18M) / 32 KB (50M) FP32 state.
       - Pillar 2 (Exact Verbatim Recall): Depth-2 Global-NoPE + Hoisted SSMax + 1 Attention Sink.
    2. Contractive Channel-Gated PARCAE Recurrence (1/R scaling, 1-D AMP-safe scalars):
       - Preserves independent per-channel decay/dt re-injection of FG2-GDN+ memory across loops.
    3. Full BReC-v13.1 backbone: 16B Full-Rank CharHead-8k/16k, Canon-k4, V0 Value Residuals, Soft-MTP.
    4. StaticBReCV14Engine: Compiled sync-free Fused R=2 & Fused R=3 Metal decode kernels running
       FG2-GDN+ in exact O(1) recurrent step with <1e-5 parity across chunk boundaries.
"""
import time
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import byte_level_token_to_bytes
from brec.morphloop import make_swa_mask
from brec.morphloop_ada import _scatter_prefill_to_ring
from brec.morphloop_v13 import (
    _canon_tail_buf,
    _global_step_v13,
    _swa_ring_step_v13,
)
from brec.morphloop_v13_1 import MorphLoopV131Model, assert_no_zero_dim_params
from brec.morphloop_v14 import (
    DecoupledFG2DeltaBranchV14,
    MorphLoopV14Config,
    make_v14_18m_config,
    make_v14_50m_config,
    make_v14_7m_config,
)
from brec.morphloop_v14_lab import _compute_loss_from_parts


class BReCV14Model(MorphLoopV131Model):
    """Production BReC-v14: Dual-Memory (Prelude FG2-GDN+ + Depth-2 Global-NoPE) + PARCAE."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = DecoupledFG2DeltaBranchV14(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=cfg.fg2_chunk_size
        )
        assert_no_zero_dim_params(self)

    def _forward_all(
        self, token_ids, e_eff=None, n_loops_override=None, zero_char=False, zero_eid=False, use_checkpoint=None
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)
        h0 = self.fg2_branch(h0)  # Dual-Memory Pillar 1: Associative FG2-GDN+ State Stream

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        gk, gv = self._build_global_kv_nope(h_mid0, v0)  # Dual-Memory Pillar 2: Depth-2 Global-NoPE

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

    def compute_loss_with_anytime(
        self, token_ids, tok_byte_lens, include_mtp=True, n_loops_override=None,
        use_checkpoint=None, anytime_w1=0.04, anytime_w2=0.08,
    ):
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, n_loops = self._forward_all(
            token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint
        )
        return _compute_loss_from_parts(
            self, token_ids, tok_byte_lens, h_final, e_eff, h_r1, h_r2, swa_mask, v0,
            include_mtp, n_loops, anytime_w1, anytime_w2,
        )


class StaticBReCV14Engine:
    """
    Compiled Dual-Memory PARCAE Inference Engine for Production BReC-v14:
      - O(1) FG2-GDN+ recurrent state update (16 KB FP32 state at 7M) + PARCAE channel-gated loops.
      - Pre-compiled sync-free Fused R=2 & Fused R=3 Metal decode kernels.
    """

    def __init__(self, model: BReCV14Model, global_cap: int = 1024):
        self.model = model
        self.cfg = model.cfg
        self.W = model.cfg.swa_window
        self.cap = int(global_cap)
        self.base = float(model.cfg.rope_theta)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap + 1, dtype=mx.int32)
        self._compile_kernels()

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

        def _run_later_parcae(h, h0, v0, glb_k, glb_v, g_mask, loc_k, loc_v, pos_arr, b_lca, b_lcc, b_gca, b_gcc):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, new_lk, new_lv, n_lca, n_lcc, _ = _swa_ring_step_v13(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base, b_lca, b_lcc, v0=v0
            )
            h_out, n_gca, n_gcc = _global_step_v13(
                m.rec.loop_global, h_mid, glb_k, glb_v, g_mask, pos_arr, b_gca, b_gcc
            )
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv, n_lca, n_lcc, n_gca, n_gcc

        def fused_r2(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, cbuf, fg2_s):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h0, fg2_s = m.fg2_branch.step_one(h0, fg2_s)

            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later_parcae(
                h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9]
            )
            hc, coda_k, coda_v, b10, b11, _ = _swa_ring_step_v13(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[10], cbuf[11], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, new_cbuf, fg2_s

        def fused_r3(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, cbuf, fg2_s):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h0, fg2_s = m.fg2_branch.step_one(h0, fg2_s)

            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later_parcae(
                h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9]
            )
            h3, loc2_k, loc2_v, b10, b11, b12, b13 = _run_later_parcae(
                h2, h0, v0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr, cbuf[10], cbuf[11], cbuf[12], cbuf[13]
            )
            hc, coda_k, coda_v, b14, b15, _ = _swa_ring_step_v13(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[14], cbuf[15], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, new_cbuf, fg2_s

        self.c_fused_r2 = mx.compile(fused_r2)
        self.c_fused_r3 = mx.compile(fused_r3)

    def _prefill_local_block(self, block, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
        B, L, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _canon_tail_buf(h_n1)
        h = block.canon_a(h_n1)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + block.o_proj(out)
        h_n2 = block.norm2(x)
        cc_buf = _canon_tail_buf(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = _scatter_prefill_to_ring(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    def _prefill_global_block(self, block, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
        B, L, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _canon_tail_buf(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + block.o_proj(out)
        h_n2 = block.norm2(x)
        cc_buf = _canon_tail_buf(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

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
        cbufs.extend([g0_ca, g0_cc])
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v = [lk0], [lv0]
        for _ in range(1, n_loops):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, lkr, lvr, lca, lcc, _ = self._prefill_local_block(m.rec.loop_local, h_in, swa_mask, v0=v0)
            loc_k.append(lkr)
            loc_v.append(lvr)
            cbufs.extend([lca, lcc])
            h_out, gca, gcc = self._prefill_global_block(lg, h_mid, k_all, v_all, g_mask, log_pos)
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

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        if state["n_loops"] == 2:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"], state["cbuf"], state["fg2_s"],
            ) = self.c_fused_r2(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"], state["cbuf"], state["fg2_s"],
            )
        else:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"], state["cbuf"], state["fg2_s"],
            ) = self.c_fused_r3(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"], state["cbuf"], state["fg2_s"],
            )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 3) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        kv_bytes = ((2 + n_loops) * ring_toks + (active_len + 1)) * 2 * n_kv * d_head * 2
        canon_bytes = (4 + 4 * n_loops) * 3 * self.cfg.d_model * 2
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        return round((kv_bytes + canon_bytes + fg2_bytes) / 1024.0, 2)

    def generate_fixed_tokens(
        self, tokenizer: Tokenizer, prompt: str, n_tokens: int = 256, rep_penalty: float = 1.12, n_loops: int = 3
    ) -> Dict[str, float]:
        prompt_ids = list(tokenizer.encode(prompt).ids) or [0]
        t0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["glb_k"], state["coda_k"], state["cbuf"], state["fg2_s"])
        prefill_ms = 1000.0 * (time.perf_counter() - t0)

        history = list(prompt_ids) + [nxt]
        gen_bytes = bytearray(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        td0 = time.perf_counter()
        for _ in range(max(1, n_tokens - 1)):
            if state["offset"] >= self.cap:
                break
            lt = self.decode_one(nxt, state)
            l_np = np.asarray(lt.astype(mx.float32), dtype=np.float32).copy()
            if rep_penalty > 1.0:
                uniq = list(set(history[-64:]))
                vals = l_np[uniq]
                l_np[uniq] = np.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
            nxt = int(np.argmax(l_np))
            history.append(nxt)
            gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        mx.eval(state["glb_k"], state["coda_k"], state["cbuf"], state["fg2_s"])
        dec_sec = max(1e-6, time.perf_counter() - td0)
        return {
            "tok_per_sec": round(n_tokens / dec_sec, 1),
            "decode_bytes_per_sec": round(len(gen_bytes) / dec_sec, 1),
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"], n_loops=n_loops),
            "prefill_ms": round(prefill_ms, 2),
        }
