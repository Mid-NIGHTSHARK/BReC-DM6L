"""
BReC-v12 (Asymmetric Elastic SSMax-Sink MorphLoop):
  Fixes all 5 structural flaws identified in our BReC-v11-Final audit with 100% dense Metal kernels:
    1. Asymmetric Split-Capacity FFNs: Wide 1x-FLOP Prelude/Coda (1408) + lean R-x-FLOP Inner Core (640).
    2. Per-Loop Specialization (LoRA-Q rank=32 + Per-Loop FiLM): Lets each loop query the pinned
       Depth-2 Global-NoPE bank through a distinct subspace at ZERO extra KV bytes.
    3. Elastic Depth Training (R in {2, 3, 4}, no dead halt_head, no anytime Coda pass): Cuts active
       compute ~18.5%, trains Fused R=2 natively, and eliminates R=4 over-thinking drift.
    4. SSMax + 1 Learned Attention Sink inside NoPEGlobalBlock: Counteracts log(n) attention dispersion
       using 100% fused Metal FlashAttention (mx.fast.scaled_dot_product_attention).
    5. CharHead-8k extended to max_token_bytes=16 (0 decode cost via folded E_eff).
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
from brec.morphchar_v4 import ReLU2MLP
from brec.morphloop import MorphLoopBlock, make_swa_mask
from brec.morphloop_ada import _scatter_prefill_to_ring, _swa_ring_step_compiled
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopV12Config:
    name: str = "brec-v12-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 16  # Upgraded from 12 -> 16 (prevents long Python identifier truncation)
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6           # d_head = 64
    n_kv_heads: int = 2        # 4 for 18M
    d_ffn_outer: int = 1408    # Wide 1x-FLOP Prelude & Coda FFNs (factual/lexical capacity)
    d_ffn_inner: int = 640     # Lean R-x-FLOP Recurrent Core FFNs (-37.5% loop FFN FLOPs!)
    lora_rank: int = 32        # Per-loop Q-subspace specialization on pinned Global-NoPE KV
    max_loop_slots: int = 4    # Dedicated per-loop adapters for loops 0, 1, 2, 3 (clamped for r>=4)
    swa_window: int = 128
    n_loops: int = 3           # Default eval depth (supports R=1..6 cleanly)
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


def make_v12_18m_config(seq_len: int = 736) -> MorphLoopV12Config:
    return MorphLoopV12Config(
        name="brec-v12-18m",
        char_hidden=320,
        id_rank=320,
        d_model=640,
        n_heads=10,
        n_kv_heads=4,          # Doubled KV bandwidth at 18M (256-dim global KV)
        d_ffn_outer=2560,
        d_ffn_inner=1280,
        lora_rank=48,
        seq_len=seq_len,
    )


class NoPEGlobalSSMaxSinkBlock(nn.Module):
    """
    Depth-2 Global-NoPE Block upgraded with:
      - Scalable-Softmax (SSMax): q *= 1 + softplus(s_h) * log(1 + pos / 128) AFTER q_norm.
      - 1 Learned Attention Sink key/value slot (permanently unmasked at slot 0).
      - Per-Loop LoRA-Q (rank k) + Per-Loop FFN FiLM modulation (0 extra KV bytes).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        lora_rank: int = 32,
        max_loop_slots: int = 4,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.max_loop_slots = max_loop_slots

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # SSMax per-head positive scaling (init softplus(-1.5) ~= 0.20)
        self.ssmax_s = mx.full((1, n_heads, 1, 1), -1.5, dtype=mx.float32)

        # 1 Learned Attention Sink (sink_v=0 at init so excess probability dumps cleanly without noise)
        self.sink_k = mx.random.normal((1, n_kv_heads, 1, self.d_head)) * 0.02
        self.sink_v = mx.zeros((1, n_kv_heads, 1, self.d_head), dtype=mx.float32)

        # Per-Loop Q-subspace LoRA (3D tensors -> routed to AdamW, uniform pytree across R=2/3/4)
        self.q_lora_A = mx.random.normal((max_loop_slots, d_model, lora_rank)) * 0.02
        self.q_lora_B = mx.zeros((max_loop_slots, lora_rank, d_model), dtype=mx.float32)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)
        self.ffn_film_scale = mx.zeros((max_loop_slots, d_model), dtype=mx.float32)
        self.ffn_film_shift = mx.zeros((max_loop_slots, d_model), dtype=mx.float32)

        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale
            self.ffn.w_down.weight = self.ffn.w_down.weight * resid_scale

    def _slot(self, r_idx: int) -> int:
        return min(int(r_idx), self.max_loop_slots - 1)

    def _q_with_lora_and_ssmax(self, h: mx.array, pos_f: mx.array, r_idx: int) -> mx.array:
        B, L, _ = h.shape
        slot = self._slot(r_idx)
        q_base = self.q_proj(h)
        q_delta = (h @ self.q_lora_A[slot].astype(h.dtype)) @ self.q_lora_B[slot].astype(h.dtype)
        q = self.q_norm((q_base + q_delta).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        q_mult = (1.0 + nn.softplus(self.ssmax_s) * mx.log1p(pos_f / 128.0)).astype(q.dtype)
        return q * q_mult

    def __call__(self, x: mx.array, pinned_kv: Tuple[mx.array, mx.array], r_idx: int = 0) -> mx.array:
        B, L, D = x.shape
        h = self.norm1(x)
        pos_f = mx.arange(L, dtype=mx.float32)[None, None, :, None]
        q = self._q_with_lora_and_ssmax(h, pos_f, r_idx)

        gk, gv = pinned_kv
        sk = mx.broadcast_to(self.sink_k.astype(gk.dtype), (B, self.n_kv_heads, 1, self.d_head))
        sv = mx.broadcast_to(self.sink_v.astype(gv.dtype), (B, self.n_kv_heads, 1, self.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]

        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=g_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)

        slot = self._slot(r_idx)
        ff = self.ffn(self.norm2(x))
        s = (1.0 + self.ffn_film_scale[slot]).astype(x.dtype)[None, None, :]
        b = self.ffn_film_shift[slot].astype(x.dtype)[None, None, :]
        return x + ff * s + b

    def step_compiled(
        self,
        x: mx.array,
        glb_k: mx.array,
        glb_v: mx.array,
        g_mask: mx.array,
        pos_arr: mx.array,
        r_idx: int,
    ) -> mx.array:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self._q_with_lora_and_ssmax(h, pos_arr.astype(mx.float32), r_idx)
        out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=self.scale, mask=g_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(out)

        slot = self._slot(r_idx)
        ff = self.ffn(self.norm2(x))
        s = (1.0 + self.ffn_film_scale[slot]).astype(x.dtype)[None, None, :]
        b = self.ffn_film_shift[slot].astype(x.dtype)[None, None, :]
        return x + ff * s + b


class RecurrentCoreV12(nn.Module):
    """Lean Step-Invariant PARCAE Core + Per-Loop FiLM + SSMax-Sink Global-NoPE."""

    def __init__(self, cfg: MorphLoopV12Config):
        super().__init__()
        self.max_loop_slots = cfg.max_loop_slots
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_inner,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = NoPEGlobalSSMaxSinkBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_inner,
            lora_rank=cfg.lora_rank, max_loop_slots=cfg.max_loop_slots, resid_scale=r_scale,
        )
        self.loc_film_scale = mx.zeros((cfg.max_loop_slots, cfg.d_model), dtype=mx.float32)
        self.loc_film_shift = mx.zeros((cfg.max_loop_slots, cfg.d_model), dtype=mx.float32)

        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.inj_proj.weight = mx.random.normal((cfg.d_model, cfg.d_model)) * 0.02
        self.decay_logit = mx.full((cfg.d_model,), 1.5)
        self.dt_logit = mx.full((cfg.d_model,), -1.5)
        self.step_scale = mx.array(1.0, dtype=mx.float32)

    def apply_loc_film(self, h_in: mx.array, h_mid_raw: mx.array, r_idx: int) -> mx.array:
        slot = min(int(r_idx), self.max_loop_slots - 1)
        s = (1.0 + self.loc_film_scale[slot]).astype(h_in.dtype)[None, None, :]
        b = self.loc_film_shift[slot].astype(h_in.dtype)[None, None, :]
        return h_in + (h_mid_raw - h_in) * s + b

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(h.dtype)[None, None, :]
        dt = mx.sigmoid(self.dt_logit).astype(h.dtype)[None, None, :]
        return decay * h + dt * self.inj_proj(self.inj_norm(h0))

    def step_later(self, h: mx.array, h0: mx.array, gk: mx.array, gv: mx.array, swa_mask: mx.array, r_idx: int) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid_raw = self.loop_local(h_in, swa_mask=swa_mask)
        h_mid = self.apply_loc_film(h_in, h_mid_raw, r_idx=r_idx)
        h_out = self.loop_global(h_mid, pinned_kv=(gk, gv), r_idx=r_idx)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class MorphLoopV12Model(nn.Module):
    def __init__(self, cfg: MorphLoopV12Config, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Full-Rank Factorized Compositional CharHead-8k (16-byte spelling encoder)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2A: Wide Prelude (1x-FLOP factual/syntax encoder, SWA-128 RoPE)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_outer, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Depth-2 Global-NoPE KV Bank (ZERO RoPE)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        # Stage 2C: Lean Recurrent Core (PARCAE + Per-Loop LoRA-Q/FiLM + SSMax-Sink Global-NoPE)
        self.rec = RecurrentCoreV12(cfg)

        # Stage 2D: Wide Coda (1x-FLOP output decoder, SWA-128 RoPE)
        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_outer, is_pinned_global=False, rope_theta=cfg.rope_theta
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

    def _ckpt_step_later(self, h: mx.array, h0: mx.array, gk: mx.array, gv: mx.array, swa_mask: mx.array, r_idx: int) -> mx.array:
        def _inner(rec_params, h_in, h0_in, gk_in, gv_in, mask_in):
            self.rec.update(rec_params)
            return self.rec.step_later(h_in, h0_in, gk_in, gv_in, mask_in, r_idx=r_idx)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h, h0, gk, gv, swa_mask)

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0: SWA-RoPE (+ FiLM[0]) -> Depth-2 Global-NoPE KV -> SSMax-Sink Global-NoPE (+ LoRA[0])
        h_mid0_raw = self.rec.loop_local(h0, swa_mask=swa_mask)
        h_mid0 = self.rec.apply_loc_film(h0, h_mid0_raw, r_idx=0)
        gk, gv = self._build_global_kv_nope(h_mid0)
        h_out0 = self.rec.loop_global(h_mid0, pinned_kv=(gk, gv), r_idx=0)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for r_idx in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, gk, gv, swa_mask, r_idx=r_idx)
            else:
                h = self.rec.step_later(h, h0, gk, gv, swa_mask, r_idx=r_idx)

        h = self.coda(h, swa_mask=swa_mask)
        return self.core_norm(h), e_eff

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
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(
            token_ids, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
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
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self, avg_loops: float = 2.70) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        pre_p = sum(v.size for _, v in tree_flatten(self.prelude.parameters()))
        coda_p = sum(v.size for _, v in tree_flatten(self.coda.parameters()))
        gkv_p = (
            sum(v.size for _, v in tree_flatten(self.global_kv_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_v_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_norm.parameters()))
        )
        # Per-loop active params (only 1 of max_loop_slots adapters executes per loop)
        rec_total = sum(v.size for _, v in tree_flatten(self.rec.parameters()))
        adapter_total = (
            self.rec.loop_global.q_lora_A.size + self.rec.loop_global.q_lora_B.size
            + self.rec.loop_global.ffn_film_scale.size + self.rec.loop_global.ffn_film_shift.size
            + self.rec.loc_film_scale.size + self.rec.loc_film_shift.size
        )
        rec_per_loop = (rec_total - adapter_total) + (adapter_total // self.cfg.max_loop_slots)
        active_core = int(round(pre_p + coda_p + gkv_p + avg_loops * rec_per_loop))
        return {
            "total": total,
            "active_core_avg": active_core,
            "active_core_r3": int(pre_p + coda_p + gkv_p + 3 * rec_per_loop),
            "active_core_r2": int(pre_p + coda_p + gkv_p + 2 * rec_per_loop),
            "adapters": adapter_total,
        }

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


class StaticV12Engine:
    """
    Compiled SWA-RoPE Circular Ring + Depth-2 SSMax-Sink Global-NoPE Engine.
      - Permanent Attention Sink sits at slot 0 of glb_k/glb_v (buffer size cap + 1).
      - Pre-compiled Sync-Free Fused R=2, Fused R=3, and Fused R=4 decode kernels!
    """

    def __init__(self, model: MorphLoopV12Model, global_cap: int = 1024):
        self.model = model
        self.cfg = model.cfg
        self.W = model.cfg.swa_window
        self.cap = int(global_cap)
        self.base = float(model.cfg.rope_theta)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap + 1, dtype=mx.int32)  # Slot 0 = permanent Attention Sink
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

        def _update_global_nope_sink(h_mid0, glb_k, glb_v, pos_arr):
            hn = m.global_kv_norm(h_mid0)
            gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3))
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)
            slot_pos = pos_arr + 1
            is_g = (g_idx == slot_pos)[None, None, :, None]
            new_gk = mx.where(is_g, gk, glb_k)
            new_gv = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=h_mid0.dtype)
            neg = mx.array(-1e9, dtype=h_mid0.dtype)
            g_mask = mx.where(g_idx <= slot_pos, zero, neg)[None, None, None, :]
            return new_gk, new_gv, g_mask

        def _run_later(h, h0, glb_k, glb_v, g_mask, loc_k, loc_v, pos_arr, r_idx: int):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid_raw, new_lk, new_lv, _, _ = _swa_ring_step_compiled(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base
            )
            h_mid = m.rec.apply_loc_film(h_in, h_mid_raw, r_idx=r_idx)
            h_out = m.rec.loop_global.step_compiled(h_mid, glb_k, glb_v, g_mask, pos_arr, r_idx=r_idx)
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv

        def _step_r0(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h_mid0_raw, loc0_k, loc0_v, _, _ = _swa_ring_step_compiled(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base)
            h_mid0 = m.rec.apply_loc_film(h0, h_mid0_raw, r_idx=0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, glb_k, glb_v, pos_arr)
            h_out0 = m.rec.loop_global.step_compiled(h_mid0, glb_k, glb_v, g_mask, pos_arr, r_idx=0)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            return h0, h1, pre_k, pre_v, glb_k, glb_v, g_mask, loc0_k, loc0_v

        def fused_r2(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v):
            h0, h1, pre_k, pre_v, glb_k, glb_v, g_mask, loc0_k, loc0_v = _step_r0(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v)
            h2, loc1_k, loc1_v = _run_later(h1, h0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, 1)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v

        def fused_r3(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v):
            h0, h1, pre_k, pre_v, glb_k, glb_v, g_mask, loc0_k, loc0_v = _step_r0(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v)
            h2, loc1_k, loc1_v = _run_later(h1, h0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, 1)
            h3, loc2_k, loc2_v = _run_later(h2, h0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr, 2)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v

        def fused_r4(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, loc3_k, loc3_v, coda_k, coda_v):
            h0, h1, pre_k, pre_v, glb_k, glb_v, g_mask, loc0_k, loc0_v = _step_r0(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v)
            h2, loc1_k, loc1_v = _run_later(h1, h0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, 1)
            h3, loc2_k, loc2_v = _run_later(h2, h0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr, 2)
            h4, loc3_k, loc3_v = _run_later(h3, h0, glb_k, glb_v, g_mask, loc3_k, loc3_v, pos_arr, 3)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h4, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, loc3_k, loc3_v, coda_k, coda_v

        self.c_fused_r2 = mx.compile(fused_r2)
        self.c_fused_r3 = mx.compile(fused_r3)
        self.c_fused_r4 = mx.compile(fused_r4)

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

        h_mid0_raw, lk0, lv0 = self._prefill_block(m.rec.loop_local, h0, swa_mask)
        h_mid0 = m.rec.apply_loc_film(h0, h_mid0_raw, r_idx=0)
        gk_t, gv_t = m._build_global_kv_nope(h_mid0)
        glb_k = mx.zeros((1, n_kv, self.cap + 1, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap + 1, d_head), dtype=gv_t.dtype)
        glb_k[:, :, 0:1, :] = m.rec.loop_global.sink_k.astype(gk_t.dtype)
        glb_v[:, :, 0:1, :] = m.rec.loop_global.sink_v.astype(gv_t.dtype)
        glb_k[:, :, 1 : T + 1, :] = gk_t
        glb_v[:, :, 1 : T + 1, :] = gv_t

        h_out0 = m.rec.loop_global(h_mid0, pinned_kv=(gk_t, gv_t), r_idx=0)
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v = [lk0], [lv0]
        for r_idx in range(1, n_loops):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid_raw, lkr, lvr = self._prefill_block(m.rec.loop_local, h_in, swa_mask)
            loc_k.append(lkr)
            loc_v.append(lvr)
            h_mid = m.rec.apply_loc_film(h_in, h_mid_raw, r_idx=r_idx)
            h_out = m.rec.loop_global(h_mid, pinned_kv=(gk_t, gv_t), r_idx=r_idx)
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
        R = state["n_loops"]
        if R == 2:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"],
            ) = self.c_fused_r2(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"],
            )
        elif R == 3:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"],
            ) = self.c_fused_r3(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"],
            )
        else:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["loc_k"][3], state["loc_v"][3],
                state["coda_k"], state["coda_v"],
            ) = self.c_fused_r4(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["loc_k"][3], state["loc_v"][3],
                state["coda_k"], state["coda_v"],
            )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 3) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        total_toks = (2 + n_loops) * ring_toks + (active_len + 1)  # +1 for Attention Sink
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
