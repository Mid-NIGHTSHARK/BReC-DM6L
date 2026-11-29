"""
BReC-v11a (MorphLoop-NoPE-7M):
  1. SWA-RoPE + Depth-2 Global-NoPE: RoPE stays strictly inside local SWA-128 rings (Prelude,
     loop_local, Coda), while the single Depth-2 Pinned Global KV bank uses ZERO RoPE (NoPE)
     for clean 2x-4x+ context-length extrapolation.
  2. Step-Invariant Contractive PARCAE Adapter: removes all step-indexed loop_emb[r] / scales[r]
     and updates state via h_in = decay * h + dt * inj_proj(h0) (0 < decay < 1), enabling stable
     arbitrary test-time depth extrapolation (R = 3, 4, 5, 6).
  3. Exact mx.checkpoint Activation Rematerialization on the recurrent loop body: slashes FP32
     training RAM far below B0's 3.99 GB with 0% gradient approximation.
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
class MorphLoopV11aConfig:
    name: str = "morphloop-v11a-nope-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2        # d_head = 64
    d_ffn: int = 1024          # 2-matrix ReLU^2 MLP
    swa_window: int = 128      # Fixed O(1) circular ring buffer (with RoPE)
    n_loops: int = 3           # Default R=3 => 8 effective layers
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


class NoPEGlobalBlock(nn.Module):
    """QKNorm + Per-Head Attention Gate + ReLU^2 block attending to Pinned Global-NoPE KV (ZERO RoPE)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)

        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale
            self.ffn.w_down.weight = self.ffn.w_down.weight * resid_scale

    def __call__(self, x: mx.array, pinned_kv: Tuple[mx.array, mx.array]) -> mx.array:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        k, v = pinned_kv
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x

    def step_compiled(self, x: mx.array, glb_k: mx.array, glb_v: mx.array, g_mask: mx.array) -> mx.array:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=self.scale, mask=g_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class RecurrentCoreV11a(nn.Module):
    """Step-Invariant Contractive PARCAE Recurrent Operator (safe for mx.checkpoint & R=4..6)."""

    def __init__(self, cfg: MorphLoopV11aConfig):
        super().__init__()
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = NoPEGlobalBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        # Step-invariant contractive PARCAE adapter: h_in = decay * h + dt * inj_proj(h0)
        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.inj_proj.weight = mx.random.normal((cfg.d_model, cfg.d_model)) * 0.02
        self.decay_logit = mx.full((cfg.d_model,), 1.5)   # sigmoid(1.5) ~= 0.82 < 1.0 (contractive!)
        self.dt_logit = mx.full((cfg.d_model,), -1.5)     # sigmoid(-1.5) ~= 0.18
        self.step_scale = mx.array(1.0, dtype=mx.float32)

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(h.dtype)[None, None, :]
        dt = mx.sigmoid(self.dt_logit).astype(h.dtype)[None, None, :]
        return decay * h + dt * self.inj_proj(self.inj_norm(h0))

    def step_later(
        self,
        h: mx.array,
        h0: mx.array,
        gk: mx.array,
        gv: mx.array,
        swa_mask: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask)
        h_out = self.loop_global(h_mid, pinned_kv=(gk, gv))
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class MorphLoopV11aModel(nn.Module):
    def __init__(self, cfg: MorphLoopV11aConfig, vocab_bytes_np: np.ndarray):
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

        # Stage 2A: Prelude (SWA-128 with RoPE)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Depth-2 Global-NoPE KV Bank (ZERO RoPE!)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        # Stage 2C: Step-Invariant Contractive PARCAE Core
        self.rec = RecurrentCoreV11a(cfg)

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

        # Loop 0: local SWA-RoPE -> Depth-2 Global-NoPE KV -> global NoPE read
        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask)
        gk, gv = self._build_global_kv_nope(h_mid0)
        h_out0 = self.rec.loop_global(h_mid0, pinned_kv=(gk, gv))
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for _ in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, gk, gv, swa_mask)
            else:
                h = self.rec.step_later(h, h0, gk, gv, swa_mask)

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
        core = total - char_head - parcae - mtp
        return {"total": total, "char_head": char_head, "core": core, "parcae": parcae, "mtp": mtp}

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


class StaticMorphLoopV11aEngine:
    """Compiled Static Circular SWA-RoPE Ring + Depth-2 Global-NoPE KV Engine (0.18x KV @ 8 KB)."""

    def __init__(self, model: MorphLoopV11aModel, global_cap: int = 1024):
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

        h_mid0, lk0, lv0 = self._prefill_block(m.rec.loop_local, h0, swa_mask)
        gk_t, gv_t = m._build_global_kv_nope(h_mid0)
        glb_k = mx.zeros((1, n_kv, self.cap, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap, d_head), dtype=gv_t.dtype)
        glb_k[:, :, :T, :] = gk_t
        glb_v[:, :, :T, :] = gv_t
        h_out0 = m.rec.loop_global(h_mid0, pinned_kv=(gk_t, gv_t))
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v = [lk0], [lv0]
        for _ in range(1, 3):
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
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        (
            logits,
            state["pre_k"], state["pre_v"],
            state["glb_k"], state["glb_v"],
            state["loc_k"][0], state["loc_v"][0],
            state["loc_k"][1], state["loc_v"][1],
            state["loc_k"][2], state["loc_v"][2],
            state["coda_k"], state["coda_v"],
        ) = self.c_fused_r3(
            mx.array([[tok_id]], dtype=mx.int32),
            mx.array(pos, dtype=mx.int32),
            state["pre_k"], state["pre_v"],
            state["glb_k"], state["glb_v"],
            state["loc_k"][0], state["loc_v"][0],
            state["loc_k"][1], state["loc_v"][1],
            state["loc_k"][2], state["loc_v"][2],
            state["coda_k"], state["coda_v"],
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        total_toks = 5 * ring_toks + active_len
        return round((total_toks * 2 * n_kv * d_head * 2) / 1024.0, 2)

    def generate_fixed_tokens(
        self, tokenizer: Tokenizer, prompt: str, n_tokens: int = 256, rep_penalty: float = 1.12
    ) -> Dict[str, float]:
        prompt_ids = list(tokenizer.encode(prompt).ids) or [0]
        t0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :])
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
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"]),
            "prefill_ms": round(prefill_ms, 2),
        }
