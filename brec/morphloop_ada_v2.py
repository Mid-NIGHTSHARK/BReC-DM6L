"""
BReC-v10.1 (MorphLoop-Ada-v2-7M, 6.66M Params):
  1. Depth-2 Pinned Global KV Bank: projects the single Global KV bank AFTER Prelude + loop_local(r=0)
     (256-token local receptive field) so Loops 1, 2, and 3 attend to phrase-level global representations
     with 0 extra parameters, 0 extra KV memory (~0.20x @ 8 KB), and 0 extra FLOPs.
  2. Rebalanced Anytime Supervision (0.04 / 0.08 on 1 seq/microbatch) + Pure R=3 Training:
     preserves monotonic R=1 > R=2 > R=3 refinement, keeps FP32 RAM < 4.0 GB, and trains our
     1.15K-param self-distilled agreement halting head cleanly.
  3. Compiled Static Circular Ring-Buffer KV Engine with Sync-Free Fused R=2 & R=3 Modes + Adaptive Exit.
"""
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import LightweightMTPHead, byte_level_token_to_bytes
from brec.morphloop import MorphLoopBlock, make_swa_mask
from brec.morphloop_ada import (
    _apply_rope_dynamic_pos,
    _bce_with_logits,
    _global_attn_step_compiled,
    _scatter_prefill_to_ring,
    _swa_ring_step_compiled,
)
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopAdaV2Config:
    name: str = "morphloop-ada-v2-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2        # d_head = 64
    d_ffn: int = 1024          # 2-matrix ReLU^2 MLP
    swa_window: int = 128      # Fixed O(1) circular ring buffer
    n_loops: int = 3           # R=3 => 8 effective layers
    max_loops: int = 4         # Allows zero-shot R=4 eval
    anytime_w1: float = 0.04   # Gentle anytime supervision for R=1 exit
    anytime_w2: float = 0.08   # Gentle anytime supervision for R=2 exit
    halt_loss_w: float = 0.08  # Self-distilled agreement BCE weight for halt_head
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v3"


class MorphLoopAdaV2Model(nn.Module):
    def __init__(self, cfg: MorphLoopAdaV2Config, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Full-Rank Factorized Compositional CharHead-8k (1.78M)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2A: Prelude (SWA-128)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Single Depth-2 Pinned Global KV Bank (projected after Prelude + loop_local[r=0])
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_rope = nn.RoPE(d_head, traditional=False, base=cfg.rope_theta)

        # Stage 2C: Weight-Tied Recurrent Core
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=True, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_emb = mx.zeros((cfg.max_loops, cfg.d_model))
        self.loop_inj_gate = mx.zeros((cfg.max_loops,))
        self.loop_step_scale = mx.ones((cfg.max_loops,))

        # Ultra-Cheap Agreement-Trained Halting Head (1.15K params: col 0 = R=1 exit, col 1 = R=2 exit)
        self.halt_norm = nn.RMSNorm(cfg.d_model)
        self.halt_head = nn.Linear(cfg.d_model, 2, bias=True)
        self.halt_head.weight = mx.random.normal((2, cfg.d_model)) * 0.02
        self.halt_head.bias = mx.zeros((2,))

        # Stage 2D: Coda (SWA-128)
        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )
        self.core_norm = nn.RMSNorm(cfg.d_model)

        # Stage 3: Single-Pass Lossless Soft-MTP (K=1)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]

    def compute_effective_embeddings(self, zero_char: bool = False, zero_eid: bool = False) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        if zero_eid:
            e_id = mx.zeros_like(e_id)
        if zero_char:
            return e_id
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.char_alpha.astype(c.dtype)
        return e_id + e_char

    def _build_global_kv(self, h_src: mx.array, offset: int = 0) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_rope(
            self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)),
            offset=offset,
        )
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        return k, v

    def forward_all_loops(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, List[mx.array], mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0 runs local SWA first -> builds Depth-2 Global KV (256-token local receptive field!)
        h_in0 = h0 + self.loop_emb[0].astype(h0.dtype)[None, None, :]
        h_mid0 = self.loop_local(h_in0, swa_mask=swa_mask)
        global_kv = self._build_global_kv(h_mid0, offset=0)
        h_out0 = self.loop_global(h_mid0, pinned_kv=global_kv)
        h = h_in0 + self.loop_step_scale[0].astype(h0.dtype) * (h_out0 - h_in0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        loop_states: List[mx.array] = [h]
        for r in range(1, n_loops):
            r_idx = min(r, self.cfg.max_loops - 1)
            h = h + self.loop_inj_gate[r_idx].astype(h.dtype) * h0
            h_in = h + self.loop_emb[r_idx].astype(h.dtype)[None, None, :]
            h_mid = self.loop_local(h_in, swa_mask=swa_mask)
            h_out = self.loop_global(h_mid, pinned_kv=global_kv)
            h = h_in + self.loop_step_scale[r_idx].astype(h.dtype) * (h_out - h_in)
            loop_states.append(h)

        h_final = self.core_norm(self.coda(h, swa_mask=swa_mask))
        return h_final, loop_states, e_eff, swa_mask

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        h_final, _, e_eff, _ = self.forward_all_loops(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid
        )
        return h_final, e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        include_anytime: bool = False,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        B, L = token_ids.shape
        h_final, loop_states, e_eff, swa_mask = self.forward_all_loops(
            token_ids, n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid
        )
        targets = token_ids[:, 1:]
        ntp_logits = h_final[:, :-1, :] @ e_eff.T
        ce_ntp = nn.losses.cross_entropy(ntp_logits, targets, reduction="none").astype(mx.float32)
        nll_sum = mx.sum(ce_ntp)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if L > shift:
                    h_k = head(h_final[:, :-shift, :])
                    ce_k = nn.losses.cross_entropy(h_k @ e_eff.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k

        # Lightweight 1-sequence anytime supervision + agreement halting (low RAM, preserves R=3 specialization)
        if include_anytime and B >= 2 and len(loop_states) >= 3:
            final_pred = mx.argmax(mx.stop_gradient(ntp_logits), axis=-1)

            h_r1 = loop_states[0][:1]
            out_r1 = self.core_norm(self.coda(h_r1, swa_mask=swa_mask))
            log_r1 = out_r1[:, :-1, :] @ e_eff.T
            ce_r1 = mx.mean(nn.losses.cross_entropy(log_r1, targets[:1], reduction="none").astype(mx.float32))
            agree_1 = (mx.argmax(mx.stop_gradient(log_r1), axis=-1) == final_pred[:1]).astype(mx.float32)
            hl_1 = self.halt_head(self.halt_norm(mx.stop_gradient(h_r1[:, :-1, :])))[:, :, 0].astype(mx.float32)
            bce_1 = mx.mean(_bce_with_logits(hl_1, agree_1))

            h_r2 = loop_states[1][1:2]
            out_r2 = self.core_norm(self.coda(h_r2, swa_mask=swa_mask))
            log_r2 = out_r2[:, :-1, :] @ e_eff.T
            ce_r2 = mx.mean(nn.losses.cross_entropy(log_r2, targets[1:2], reduction="none").astype(mx.float32))
            agree_2 = (mx.argmax(mx.stop_gradient(log_r2), axis=-1) == final_pred[1:2]).astype(mx.float32)
            hl_2 = self.halt_head(self.halt_norm(mx.stop_gradient(h_r2[:, :-1, :])))[:, :, 1].astype(mx.float32)
            bce_2 = mx.mean(_bce_with_logits(hl_2, agree_2))

            total_loss = (
                total_loss
                + self.cfg.anytime_w1 * ce_r1
                + self.cfg.anytime_w2 * ce_r2
                + self.cfg.halt_loss_w * (bce_1 + bce_2)
            )
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        char_head = (
            sum(v.size for _, v in tree_flatten(self.id_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.id_up.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_down.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_up.parameters()))
            + self.char_alpha.size
        )
        halt = sum(v.size for _, v in tree_flatten(self.halt_norm.parameters())) + sum(
            v.size for _, v in tree_flatten(self.halt_head.parameters())
        )
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - char_head - halt - mtp
        return {"total": total, "char_head": char_head, "core": core, "halt": halt, "mtp": mtp}

    def generate(
        self,
        prompt: str,
        tokenizer: Tokenizer,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stop_char: str = "",
        use_speculative: bool = False,
    ) -> Tuple[str, Dict[str, float]]:
        return _generate_with_mtp(
            self, self.compute_effective_embeddings(), prompt, tokenizer, max_new_bytes, temperature, top_p, stop_char, use_speculative
        )


class StaticMorphLoopV2Engine:
    """
    Compiled Static Circular Ring-Buffer + Depth-2 Global KV Engine for MorphLoopAdaV2Model:
      - Sync-free fused compiled kernels for BOTH R=3 (c_fused_r3) AND fast R=2 (c_fused_r2).
      - Token-level adaptive early-exit (0.0 < exit_thresh < 1.0) with Zero-FLOP KV-Carry.
    """

    def __init__(self, model: MorphLoopAdaV2Model, global_cap: int = 1024):
        self.model = model
        self.cfg = model.cfg
        self.W = model.cfg.swa_window
        self.cap = int(global_cap)
        self.base = float(model.cfg.rope_theta)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap, dtype=mx.int32)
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

        def _update_depth2_global(h_mid0, glb_k, glb_v, pos_arr):
            hn = m.global_kv_norm(h_mid0)
            gk = _apply_rope_dynamic_pos(
                m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)),
                pos_arr,
                base=base,
            )
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)
            is_g = (g_idx == pos_arr)[None, None, :, None]
            new_gk = mx.where(is_g, gk, glb_k)
            new_gv = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=h_mid0.dtype)
            neg = mx.array(-1e9, dtype=h_mid0.dtype)
            g_mask = mx.where(g_idx <= pos_arr, zero, neg)[None, None, None, :]
            return new_gk, new_gv, g_mask

        def _run_loop0(h0, glb_k, glb_v, loc0_k, loc0_v, pos_arr):
            h_in0 = h0 + m.loop_emb[0].astype(h0.dtype)[None, None, :]
            h_mid0, new_lk0, new_lv0, kt0, vt0 = _swa_ring_step_compiled(
                m.loop_local, h_in0, loc0_k, loc0_v, pos_arr, w_idx, W, base
            )
            glb_k, glb_v, g_mask = _update_depth2_global(h_mid0, glb_k, glb_v, pos_arr)
            h_out0 = _global_attn_step_compiled(m.loop_global, h_mid0, glb_k, glb_v, pos_arr, g_mask, base)
            h1 = h_in0 + m.loop_step_scale[0].astype(h0.dtype) * (h_out0 - h_in0)
            return h1, glb_k, glb_v, g_mask, new_lk0, new_lv0, kt0, vt0

        def _run_later_loop(h0, h, r: int, glb_k, glb_v, loc_k, loc_v, pos_arr, g_mask):
            h = h + m.loop_inj_gate[r].astype(h.dtype) * h0
            h_in = h + m.loop_emb[r].astype(h.dtype)[None, None, :]
            h_mid, new_lk, new_lv, kt, vt = _swa_ring_step_compiled(
                m.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base
            )
            h_out = _global_attn_step_compiled(m.loop_global, h_mid, glb_k, glb_v, pos_arr, g_mask, base)
            h_next = h_in + m.loop_step_scale[r].astype(h.dtype) * (h_out - h_in)
            return h_next, new_lk, new_lv, kt, vt

        def _carry(pos_arr, ring_k, ring_v, kt, vt):
            slot = mx.remainder(pos_arr, W)
            is_slot = (w_idx == slot)[None, None, :, None]
            return mx.where(is_slot, kt, ring_k), mx.where(is_slot, vt, ring_v)

        def step_r1(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h1, glb_k, glb_v, g_mask, loc0_k, loc0_v, kt0, vt0 = _run_loop0(h0, glb_k, glb_v, loc0_k, loc0_v, pos_arr)
            p_halt0 = mx.sigmoid(m.halt_head(m.halt_norm(h1))[0, 0, 0].astype(mx.float32))
            return h0, h1, p_halt0, pre_k, pre_v, glb_k, glb_v, g_mask, loc0_k, loc0_v, kt0, vt0

        def step_r2(h0, h1, pos_arr, glb_k, glb_v, g_mask, loc1_k, loc1_v):
            h2, loc1_k, loc1_v, kt1, vt1 = _run_later_loop(h0, h1, 1, glb_k, glb_v, loc1_k, loc1_v, pos_arr, g_mask)
            p_halt1 = mx.sigmoid(m.halt_head(m.halt_norm(h2))[0, 0, 1].astype(mx.float32))
            return h2, p_halt1, loc1_k, loc1_v, kt1, vt1

        def step_r3(h0, h2, pos_arr, glb_k, glb_v, g_mask, loc2_k, loc2_v):
            h3, loc2_k, loc2_v, _, _ = _run_later_loop(h0, h2, 2, glb_k, glb_v, loc2_k, loc2_v, pos_arr, g_mask)
            return h3, loc2_k, loc2_v

        def coda_logits(h, pos_arr, coda_k, coda_v):
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], coda_k, coda_v

        def fused_r2_decode(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h1, glb_k, glb_v, g_mask, loc0_k, loc0_v, _, _ = _run_loop0(h0, glb_k, glb_v, loc0_k, loc0_v, pos_arr)
            h2, loc1_k, loc1_v, kt1, vt1 = _run_later_loop(h0, h1, 1, glb_k, glb_v, loc1_k, loc1_v, pos_arr, g_mask)
            loc2_k, loc2_v = _carry(pos_arr, loc2_k, loc2_v, kt1, vt1)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v

        def fused_r3_decode(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h1, glb_k, glb_v, g_mask, loc0_k, loc0_v, _, _ = _run_loop0(h0, glb_k, glb_v, loc0_k, loc0_v, pos_arr)
            h2, loc1_k, loc1_v, _, _ = _run_later_loop(h0, h1, 1, glb_k, glb_v, loc1_k, loc1_v, pos_arr, g_mask)
            h3, loc2_k, loc2_v, _, _ = _run_later_loop(h0, h2, 2, glb_k, glb_v, loc2_k, loc2_v, pos_arr, g_mask)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v

        self.c_step_r1 = mx.compile(step_r1)
        self.c_step_r2 = mx.compile(step_r2)
        self.c_step_r3 = mx.compile(step_r3)
        self.c_carry_ring = mx.compile(_carry)
        self.c_coda_logits = mx.compile(coda_logits)
        self.c_fused_r2 = mx.compile(fused_r2_decode)
        self.c_fused_r3 = mx.compile(fused_r3_decode)

    def _prefill_block(self, block: MorphLoopBlock, x: mx.array, swa_mask: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        B, L, D = x.shape
        h = block.norm1(x)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + block.o_proj(out)
        x = x + block.ffn(block.norm2(x))
        rk, rv = _scatter_prefill_to_ring(k, v, self.W)
        return x, rk, rv

    def prefill(self, token_ids: mx.array) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds global_cap {self.cap}"
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)
        h0, pre_k, pre_v = self._prefill_block(m.prelude, x, swa_mask)

        # Loop 0 local SWA -> Depth-2 Global KV
        h_in0 = h0 + m.loop_emb[0].astype(h0.dtype)[None, None, :]
        h_mid0, lk0, lv0 = self._prefill_block(m.loop_local, h_in0, swa_mask)
        gk_t, gv_t = m._build_global_kv(h_mid0, offset=0)
        glb_k = mx.zeros((1, n_kv, self.cap, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap, d_head), dtype=gv_t.dtype)
        glb_k[:, :, :T, :] = gk_t
        glb_v[:, :, :T, :] = gv_t
        h_out0 = m.loop_global(h_mid0, pinned_kv=(gk_t, gv_t))
        h = h_in0 + m.loop_step_scale[0].astype(h0.dtype) * (h_out0 - h_in0)

        loc_k, loc_v = [lk0], [lv0]
        for r in range(1, 3):
            h = h + m.loop_inj_gate[r].astype(h.dtype) * h0
            h_in = h + m.loop_emb[r].astype(h.dtype)[None, None, :]
            h_mid, lkr, lvr = self._prefill_block(m.loop_local, h_in, swa_mask)
            loc_k.append(lkr)
            loc_v.append(lvr)
            h_out = m.loop_global(h_mid, pinned_kv=(gk_t, gv_t))
            h = h_in + m.loop_step_scale[r].astype(h.dtype) * (h_out - h_in)

        hc, coda_k, coda_v = self._prefill_block(m.coda, h, swa_mask)
        logits = m.core_norm(hc) @ self.e_eff.T
        state = {
            "pre_k": pre_k, "pre_v": pre_v,
            "glb_k": glb_k, "glb_v": glb_v,
            "loc_k": loc_k, "loc_v": loc_v,
            "coda_k": coda_k, "coda_v": coda_v,
            "offset": T,
        }
        return logits, state

    def decode_one(self, tok_id: int, state: Dict[str, Any], exit_thresh: float = 1.0, fast_r2: bool = False) -> Tuple[mx.array, int]:
        pos = state["offset"]
        pos_arr = mx.array(pos, dtype=mx.int32)
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)

        if fast_r2:
            (
                logits,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2],
                state["coda_k"], state["coda_v"],
            ) = self.c_fused_r2(
                tok_arr, pos_arr,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2],
                state["coda_k"], state["coda_v"],
            )
            state["offset"] = pos + 1
            return logits, 2

        if exit_thresh >= 1.0:
            (
                logits,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2],
                state["coda_k"], state["coda_v"],
            ) = self.c_fused_r3(
                tok_arr, pos_arr,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2],
                state["coda_k"], state["coda_v"],
            )
            state["offset"] = pos + 1
            return logits, 3

        (
            h0, h1, p_halt0,
            state["pre_k"], state["pre_v"],
            state["glb_k"], state["glb_v"], g_mask,
            state["loc_k"][0], state["loc_v"][0], kt0, vt0,
        ) = self.c_step_r1(
            tok_arr, pos_arr,
            state["pre_k"], state["pre_v"],
            state["glb_k"], state["glb_v"],
            state["loc_k"][0], state["loc_v"][0],
        )
        mx.eval(p_halt0)
        if float(p_halt0.item()) >= exit_thresh:
            state["loc_k"][1], state["loc_v"][1] = self.c_carry_ring(pos_arr, state["loc_k"][1], state["loc_v"][1], kt0, vt0)
            state["loc_k"][2], state["loc_v"][2] = self.c_carry_ring(pos_arr, state["loc_k"][2], state["loc_v"][2], kt0, vt0)
            logits, state["coda_k"], state["coda_v"] = self.c_coda_logits(h1, pos_arr, state["coda_k"], state["coda_v"])
            state["offset"] = pos + 1
            return logits, 1

        h2, p_halt1, state["loc_k"][1], state["loc_v"][1], kt1, vt1 = self.c_step_r2(
            h0, h1, pos_arr, state["glb_k"], state["glb_v"], g_mask, state["loc_k"][1], state["loc_v"][1]
        )
        mx.eval(p_halt1)
        if float(p_halt1.item()) >= exit_thresh:
            state["loc_k"][2], state["loc_v"][2] = self.c_carry_ring(pos_arr, state["loc_k"][2], state["loc_v"][2], kt1, vt1)
            logits, state["coda_k"], state["coda_v"] = self.c_coda_logits(h2, pos_arr, state["coda_k"], state["coda_v"])
            state["offset"] = pos + 1
            return logits, 2

        h3, state["loc_k"][2], state["loc_v"][2] = self.c_step_r3(
            h0, h2, pos_arr, state["glb_k"], state["glb_v"], g_mask, state["loc_k"][2], state["loc_v"][2]
        )
        logits, state["coda_k"], state["coda_v"] = self.c_coda_logits(h3, pos_arr, state["coda_k"], state["coda_v"])
        state["offset"] = pos + 1
        return logits, 3

    def live_kv_fp16_kb(self, active_len: int) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        total_toks = 5 * ring_toks + active_len
        return round((total_toks * 2 * n_kv * d_head * 2) / 1024.0, 2)

    def generate_greedy(
        self,
        tokenizer: Tokenizer,
        prompt: str,
        max_new_bytes: int = 256,
        exit_thresh: float = 1.0,
        fast_r2: bool = False,
        stop_char: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        prompt_ids = list(tokenizer.encode(prompt).ids)
        if not prompt_ids:
            prompt_ids = [0]

        t_pre0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :])
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["glb_k"], state["coda_k"])
        prefill_ms = 1000.0 * (time.perf_counter() - t_pre0)

        gen_bytes = bytearray()
        toks_emitted = 0
        loops_used: List[int] = []
        stop_b = stop_char.encode("utf-8") if stop_char else b""

        def _consume(tid: int) -> bool:
            nonlocal toks_emitted
            raw_b = byte_level_token_to_bytes(tokenizer.id_to_token(tid))
            toks_emitted += 1
            if stop_b and stop_b in raw_b:
                gen_bytes.extend(raw_b[: raw_b.index(stop_b)])
                return True
            gen_bytes.extend(raw_b)
            return len(gen_bytes) >= max_new_bytes

        t_dec0 = time.perf_counter()
        stopped = _consume(nxt)
        while not stopped and state["offset"] < self.cap:
            logits_t, r_used = self.decode_one(nxt, state, exit_thresh=exit_thresh, fast_r2=fast_r2)
            nxt = int(mx.argmax(logits_t).item())
            loops_used.append(r_used)
            stopped = _consume(nxt)
        mx.eval(state["glb_k"], state["coda_k"])
        decode_sec = max(1e-6, time.perf_counter() - t_dec0)

        n_bytes = len(gen_bytes[:max_new_bytes])
        avg_r = float(np.mean(loops_used)) if loops_used else (2.0 if fast_r2 else 3.0)
        return bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace"), {
            "prompt_tokens": float(len(prompt_ids)),
            "bytes_generated": float(n_bytes),
            "tokens_emitted": float(toks_emitted),
            "avg_loops": round(avg_r, 3),
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(1000.0 * decode_sec, 2),
            "tok_per_sec": round(toks_emitted / decode_sec, 1),
            "decode_bytes_per_sec": round(n_bytes / decode_sec, 1),
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"]),
        }

    def generate_fixed_tokens(
        self,
        tokenizer: Tokenizer,
        prompt: str,
        n_tokens: int = 256,
        rep_penalty: float = 1.12,
        exit_thresh: float = 1.0,
        fast_r2: bool = False,
    ) -> Dict[str, float]:
        """Exact fixed-token throughput benchmark with mild repetition penalty (zero 1-byte loop distortion)."""
        prompt_ids = list(tokenizer.encode(prompt).ids)
        if not prompt_ids:
            prompt_ids = [0]

        t_pre0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :])
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["glb_k"], state["coda_k"])
        prefill_ms = 1000.0 * (time.perf_counter() - t_pre0)

        history = list(prompt_ids) + [nxt]
        gen_bytes = bytearray(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        loops_used: List[int] = []

        t_dec0 = time.perf_counter()
        for _ in range(max(1, n_tokens - 1)):
            if state["offset"] >= self.cap:
                break
            logits_t, r_used = self.decode_one(nxt, state, exit_thresh=exit_thresh, fast_r2=fast_r2)
            loops_used.append(r_used)
            if rep_penalty > 1.0:
                l_np = np.asarray(logits_t.astype(mx.float32), dtype=np.float32).copy()
                uniq = list(set(history[-64:]))
                vals = l_np[uniq]
                l_np[uniq] = np.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
                nxt = int(np.argmax(l_np))
            else:
                nxt = int(mx.argmax(logits_t).item())
            history.append(nxt)
            gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        mx.eval(state["glb_k"], state["coda_k"])
        decode_sec = max(1e-6, time.perf_counter() - t_dec0)

        toks = len(loops_used) + 1
        n_bytes = len(gen_bytes)
        avg_r = float(np.mean(loops_used)) if loops_used else (2.0 if fast_r2 else 3.0)
        return {
            "tokens": float(toks),
            "bytes": float(n_bytes),
            "avg_loops": round(avg_r, 3),
            "prefill_ms": round(prefill_ms, 2),
            "tok_per_sec": round(toks / decode_sec, 1),
            "decode_bytes_per_sec": round(n_bytes / decode_sec, 1),
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"]),
        }
