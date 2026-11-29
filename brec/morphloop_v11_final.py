"""
BReC-v11-Final & BReC-v11b.2-MoR:
  1. MorphLoopV11FinalModel (6.81M @ d=384, ~18.4M @ d=640):
       - Full-Rank Folded CharHead-8k + SWA-128 (RoPE) + Depth-2 Global-NoPE KV (0.18x @ 8 KB)
       - Step-Invariant Contractive PARCAE Core + exact mx.checkpoint rematerialization
       - Gentle Rebalanced Anytime Supervision (0.04 / 0.08 on 1 seq) + Sync-Free Fused R=2 & R=3 Ring Engine
  2. MorphLoopMoRV2Model (6.81M total | ~6.69M Active Core):
       - Strictly Causal Uncollapsible Mixture-of-Recursions (100% -> 50% -> 25%):
         Bounded tanh(-1, +1) router logits + external dynamic bias + straight-through unit gates (1.0).
       - Mathematically impossible for weights to overpower the dynamic bias controller.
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
    _bce_with_logits,
    _scatter_prefill_to_ring,
    _swa_ring_step_compiled,
)
from brec.morphloop_v11a import RecurrentCoreV11a
from brec.morphloop_v11b_mor import MorphLoopMoRConfig, RecurrentCoreMoR
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopV11FinalConfig:
    name: str = "brec-v11-final-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 (7M) | 320 + 320 = 640 (18M) => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6           # d_head = 64 (10 heads for d=640)
    n_kv_heads: int = 2
    d_ffn: int = 1024          # 1920 for 18M
    swa_window: int = 128
    n_loops: int = 3           # R=3 => 8 effective layers
    anytime_w1: float = 0.04
    anytime_w2: float = 0.08
    halt_loss_w: float = 0.08
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


def make_v11_final_18m_config(seq_len: int = 736) -> MorphLoopV11FinalConfig:
    return MorphLoopV11FinalConfig(
        name="brec-v11-final-18m",
        char_hidden=320,
        id_rank=320,
        d_model=640,
        n_heads=10,
        n_kv_heads=2,
        d_ffn=1920,
        seq_len=seq_len,
    )


class MorphLoopV11FinalModel(nn.Module):
    def __init__(self, cfg: MorphLoopV11FinalConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Full-Rank Factorized Compositional CharHead-8k
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2A: Prelude (SWA-128 with RoPE)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Depth-2 Global-NoPE KV Bank (ZERO RoPE)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        # Stage 2C: Step-Invariant Contractive PARCAE Core
        self.rec = RecurrentCoreV11a(cfg)

        # Agreement-Trained Halting Head (1.15K params at d=384)
        self.halt_norm = nn.RMSNorm(cfg.d_model)
        self.halt_head = nn.Linear(cfg.d_model, 2, bias=True)
        self.halt_head.weight = mx.random.normal((2, cfg.d_model)) * 0.02
        self.halt_head.bias = mx.zeros((2,))

        # Stage 2D: Coda (SWA-128 with RoPE)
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

    def _build_global_kv_nope(self, h_src: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3))
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        return k, v

    def _ckpt_step_later(self, h: mx.array, h0: mx.array, gk: mx.array, gv: mx.array, swa_mask: mx.array) -> mx.array:
        def _inner(rec_params, h_in, h0_in, gk_in, gv_in, mask_in):
            self.rec.update(rec_params)
            return self.rec.step_later(h_in, h0_in, gk_in, gv_in, mask_in)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h, h0, gk, gv, swa_mask)

    def forward_all_loops(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, List[mx.array], mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0: SWA-RoPE -> Depth-2 Global-NoPE KV -> Global-NoPE read
        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask)
        gk, gv = self._build_global_kv_nope(h_mid0)
        h_out0 = self.rec.loop_global(h_mid0, pinned_kv=(gk, gv))
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        loop_states: List[mx.array] = [h]
        for _ in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, gk, gv, swa_mask)
            else:
                h = self.rec.step_later(h, h0, gk, gv, swa_mask)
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
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        h_final, _, e_eff, _ = self.forward_all_loops(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
        )
        return h_final, e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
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
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        B, L = token_ids.shape
        h_final, loop_states, e_eff, swa_mask = self.forward_all_loops(
            token_ids, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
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

        # Gentle 1-sequence anytime supervision + agreement halting (trains sharp Fused R=2 mode!)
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
        parcae = (
            sum(v.size for _, v in tree_flatten(self.rec.inj_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.rec.inj_proj.parameters()))
            + self.rec.decay_logit.size + self.rec.dt_logit.size + self.rec.step_scale.size
        )
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        return {"total": total, "char_head": char_head, "parcae": parcae, "mtp": mtp}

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


class StaticV11FinalEngine:
    """Compiled SWA-RoPE Circular Ring + Depth-2 Global-NoPE KV Engine with Sync-Free Fused R=2 & R=3."""

    def __init__(self, model: MorphLoopV11FinalModel, global_cap: int = 1024):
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

        def _update_global_nope(h_mid0, glb_k, glb_v, pos_arr):
            hn = m.global_kv_norm(h_mid0)
            gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3))
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)
            is_g = (g_idx == pos_arr)[None, None, :, None]
            new_gk = mx.where(is_g, gk, glb_k)
            new_gv = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=h_mid0.dtype)
            neg = mx.array(-1e9, dtype=h_mid0.dtype)
            g_mask = mx.where(g_idx <= pos_arr, zero, neg)[None, None, None, :]
            return new_gk, new_gv, g_mask

        def _run_later(h, h0, glb_k, glb_v, g_mask, loc_k, loc_v, pos_arr):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, new_lk, new_lv, _, _ = _swa_ring_step_compiled(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base
            )
            h_out = m.rec.loop_global.step_compiled(h_mid, glb_k, glb_v, g_mask)
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv

        def fused_r2_decode(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h_mid0, loc0_k, loc0_v, _, _ = _swa_ring_step_compiled(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base)
            glb_k, glb_v, g_mask = _update_global_nope(h_mid0, glb_k, glb_v, pos_arr)
            h_out0 = m.rec.loop_global.step_compiled(h_mid0, glb_k, glb_v, g_mask)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v = _run_later(h1, h0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v

        def fused_r3_decode(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h_mid0, loc0_k, loc0_v, _, _ = _swa_ring_step_compiled(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base)
            glb_k, glb_v, g_mask = _update_global_nope(h_mid0, glb_k, glb_v, pos_arr)
            h_out0 = m.rec.loop_global.step_compiled(h_mid0, glb_k, glb_v, g_mask)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v = _run_later(h1, h0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr)
            h3, loc2_k, loc2_v = _run_later(h2, h0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v

        self.c_fused_r2 = mx.compile(fused_r2_decode)
        self.c_fused_r3 = mx.compile(fused_r3_decode)

    def _prefill_block(self, block: MorphLoopBlock, x: mx.array, swa_mask: mx.array):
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

    def prefill(self, token_ids: mx.array, n_loops: int = 3) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds global_cap {self.cap}"
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)
        h0, pre_k, pre_v = self._prefill_block(m.prelude, x, swa_mask)

        h_mid0, lk0, lv0 = self._prefill_block(m.rec.loop_local, h0, swa_mask)
        gk_t, gv_t = m._build_global_kv_nope(h_mid0)
        glb_k = mx.zeros((1, n_kv, self.cap, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap, d_head), dtype=gv_t.dtype)
        glb_k[:, :, :T, :] = gk_t
        glb_v[:, :, :T, :] = gv_t
        h_out0 = m.rec.loop_global(h_mid0, pinned_kv=(gk_t, gv_t))
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v = [lk0], [lv0]
        for _ in range(1, n_loops):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, lkr, lvr = self._prefill_block(m.rec.loop_local, h_in, swa_mask)
            loc_k.append(lkr)
            loc_v.append(lvr)
            h_out = m.rec.loop_global(h_mid, pinned_kv=(gk_t, gv_t))
            h = h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in)

        hc, coda_k, coda_v = self._prefill_block(m.coda, h, swa_mask)
        return m.core_norm(hc) @ self.e_eff.T, {
            "pre_k": pre_k, "pre_v": pre_v,
            "glb_k": glb_k, "glb_v": glb_v,
            "loc_k": loc_k, "loc_v": loc_v,
            "coda_k": coda_k, "coda_v": coda_v,
            "offset": T, "n_loops": n_loops,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        if state["n_loops"] == 2:
            (
                logits,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"],
            ) = self.c_fused_r2(
                tok_arr, pos_arr,
                state["pre_k"], state["pre_v"],
                state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0],
                state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"],
            )
        else:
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
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 3) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        total_toks = (2 + n_loops) * ring_toks + active_len
        return round((total_toks * 2 * n_kv * d_head * 2) / 1024.0, 2)

    def generate_fixed_tokens(
        self, tokenizer: Tokenizer, prompt: str, n_tokens: int = 256, rep_penalty: float = 1.12, n_loops: int = 3
    ) -> Dict[str, float]:
        prompt_ids = list(tokenizer.encode(prompt).ids) or [0]
        t0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["glb_k"], state["coda_k"])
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
        mx.eval(state["glb_k"], state["coda_k"])
        dec_sec = max(1e-6, time.perf_counter() - td0)
        return {
            "tok_per_sec": round(n_tokens / dec_sec, 1),
            "decode_bytes_per_sec": round(len(gen_bytes) / dec_sec, 1),
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"], n_loops=n_loops),
            "prefill_ms": round(prefill_ms, 2),
        }


# ======================================================================================
# BReC-v11b.2: UNCOLLAPSIBLE BOUNDED-TANH CAUSAL MIXTURE-OF-RECURSIONS (MoR-v2)
# ======================================================================================

def _causal_pack_sg(want: mx.array, cap_k: int) -> Tuple[mx.array, mx.array]:
    """100% strictly causal fixed-capacity packing with stop_gradient on discrete indices."""
    _, L = want.shape
    K = min(L, max(1, int(cap_k)))
    rank = mx.cumsum(want.astype(mx.int32), axis=1) - 1
    selected = want & (rank < K)
    idx = mx.arange(L, dtype=mx.int32)[None, :]
    key = mx.where(selected, idx, mx.array(L, dtype=mx.int32) + idx)
    order = mx.stop_gradient(mx.argsort(key, axis=1)[:, :K])
    valid = mx.stop_gradient(mx.take_along_axis(selected, order, axis=1))
    return order, valid


class MorphLoopMoRV2Model(nn.Module):
    """
    Uncollapsible Strictly-Causal MoR (100% -> 50% -> 25%):
      - Router score is bounded via tanh(...) in (-1, +1).
      - External dynamic bias dyn_b in [-1.25, +1.25] is mathematically guaranteed to control
        exact routed fractions (at +1.05 -> 100% routed; at -1.05 -> 0% routed).
      - Straight-through unit gate (forward=1.0) eliminates gradient incentive to suppress Loop 2/3.
    """

    def __init__(self, cfg: MorphLoopMoRConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        self.rec = RecurrentCoreMoR(cfg)
        self.r_norm1 = nn.RMSNorm(cfg.d_model)
        self.router1 = nn.Linear(cfg.d_model, 1, bias=False)
        self.router1.weight = mx.random.normal((1, cfg.d_model)) * 0.02

        self.r_norm2 = nn.RMSNorm(cfg.d_model)
        self.router2 = nn.Linear(cfg.d_model, 1, bias=False)
        self.router2.weight = mx.random.normal((1, cfg.d_model)) * 0.02

        # Stored biases (saved in safetensors; updated ONLY by external PI controller, stop-grad inside forward)
        self.dyn_b1 = mx.array([0.0], dtype=mx.float32)
        self.dyn_b2 = mx.array([0.0], dtype=mx.float32)

        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )
        self.core_norm = nn.RMSNorm(cfg.d_model)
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

    def _build_global_kv_nope(self, h_src: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3))
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        return k, v

    def _ckpt_step_packed(self, h_p, h0_p, pos_p, valid_p, gk, gv) -> mx.array:
        def _inner(rec_params, hp, h0p, pp, vp, gki, gvi):
            self.rec.update(rec_params)
            return self.rec.step_packed(hp, h0p, pp, vp, gki, gvi)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h_p, h0_p, pos_p, valid_p, gk, gv)

    def forward_mor(
        self,
        token_ids: mx.array,
        b1: Optional[mx.array] = None,
        b2: Optional[mx.array] = None,
        e_eff: Optional[mx.array] = None,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0 (100% of tokens)
        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask)
        gk, gv = self._build_global_kv_nope(h_mid0)
        h_out0 = self.rec.loop_global(h_mid0, pinned_kv=(gk, gv))
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        b_idx = mx.arange(B, dtype=mx.int32)[:, None]
        bias1 = mx.stop_gradient(self.dyn_b1 if b1 is None else b1).astype(mx.float32)
        bias2 = mx.stop_gradient(self.dyn_b2 if b2 is None else b2).astype(mx.float32)

        # Loop 1: Bounded-Tanh Causal Routing + Straight-Through Unit Gate
        s1 = mx.tanh(self.router1(self.r_norm1(h)).squeeze(-1).astype(mx.float32))
        l1 = s1 + bias1
        want1 = l1 >= 0.0
        cap1 = L if full_capacity else max(1, int(math.ceil(self.cfg.cap_r2 * L)))
        ord1, val1 = _causal_pack_sg(want1, cap1)

        h1_p = h[b_idx, ord1]
        h0_p1 = h0[b_idx, ord1]
        p1_p = mx.sigmoid(3.0 * l1[b_idx, ord1])
        st1 = 1.0 + (p1_p - mx.stop_gradient(p1_p))
        h2_raw = self._ckpt_step_packed(h1_p, h0_p1, ord1, val1, gk, gv) if do_ckpt else self.rec.step_packed(h1_p, h0_p1, ord1, val1, gk, gv)

        w1_gate = (st1 * val1.astype(mx.float32)).astype(h.dtype)[:, :, None]
        delta1 = w1_gate * (h2_raw - h1_p)
        h2_p = h1_p + delta1
        h = h.at[b_idx, ord1].add(delta1)

        # Loop 2: Bounded-Tanh Causal Routing on Loop-1 tokens + Straight-Through Unit Gate
        s2_p1 = mx.tanh(self.router2(self.r_norm2(h2_p)).squeeze(-1).astype(mx.float32))
        l2_p1 = s2_p1 + bias2
        want2_p1 = val1 & (l2_p1 >= 0.0)
        cap2 = min(ord1.shape[1], L if full_capacity else max(1, int(math.ceil(self.cfg.cap_r3 * L))))
        sub2, val2 = _causal_pack_sg(want2_p1, cap2)

        pos2 = ord1[b_idx, sub2]
        h2_p2 = h2_p[b_idx, sub2]
        h0_p2 = h0_p1[b_idx, sub2]
        p2_p2 = mx.sigmoid(3.0 * l2_p1[b_idx, sub2])
        st2 = 1.0 + (p2_p2 - mx.stop_gradient(p2_p2))
        h3_raw = self._ckpt_step_packed(h2_p2, h0_p2, pos2, val2, gk, gv) if do_ckpt else self.rec.step_packed(h2_p2, h0_p2, pos2, val2, gk, gv)

        w2_gate = (st2 * val2.astype(mx.float32)).astype(h.dtype)[:, :, None]
        delta2 = w2_gate * (h3_raw - h2_p2)
        h = h.at[b_idx, pos2].add(delta2)

        h = self.coda(h, swa_mask=swa_mask)
        frac_r2 = mx.sum(val1.astype(mx.float32)) / float(B * L)
        frac_r3 = mx.sum(val2.astype(mx.float32)) / float(B * L)
        return self.core_norm(h), e_eff, frac_r2, frac_r3

    def forward_hidden(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, full_capacity: bool = True, **kwargs):
        h, e_eff, _, _ = self.forward_mor(token_ids, e_eff=e_eff, use_checkpoint=False, full_capacity=full_capacity)
        return h, e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, use_checkpoint: Optional[bool] = False, full_capacity: bool = True) -> mx.array:
        h, e_eff, _, _ = self.forward_mor(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint, full_capacity=full_capacity)
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        b1: Optional[mx.array] = None,
        b2: Optional[mx.array] = None,
        include_mtp: bool = True,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        h, e_eff, frac_r2, frac_r3 = self.forward_mor(
            token_ids, b1=b1, b2=b2, use_checkpoint=use_checkpoint, full_capacity=full_capacity
        )
        targets = token_ids[:, 1:]
        ntp_logits = h[:, :-1, :] @ e_eff.T
        ce_ntp = nn.losses.cross_entropy(ntp_logits, targets, reduction="none").astype(mx.float32)
        nll_sum = mx.sum(ce_ntp)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    h_k = head(h[:, :-shift, :])
                    ce_k = nn.losses.cross_entropy(h_k @ e_eff.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k
        return total_loss, exact_bpb, n_bytes, frac_r2, frac_r3

    def count_parameters(self, avg_r2: Optional[float] = None, avg_r3: Optional[float] = None) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        pre_p = sum(v.size for _, v in tree_flatten(self.prelude.parameters()))
        coda_p = sum(v.size for _, v in tree_flatten(self.coda.parameters()))
        gkv_p = (
            sum(v.size for _, v in tree_flatten(self.global_kv_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_v_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_norm.parameters()))
        )
        rec_p = sum(v.size for _, v in tree_flatten(self.rec.parameters()))
        r2_f = self.cfg.target_r2 if avg_r2 is None else float(avg_r2)
        r3_f = self.cfg.target_r3 if avg_r3 is None else float(avg_r3)
        active_core = int(round(pre_p + gkv_p + (1.0 + r2_f + r3_f) * rec_p + coda_p))
        return {"total": total, "active_core_per_tok": active_core}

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
