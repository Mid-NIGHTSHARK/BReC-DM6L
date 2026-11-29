"""
BReC-v11b (MorphLoop-MoR-7M): Strictly Causal Mixture-of-Recursions (MoR) + Recursion-Wise KV Cache.
  - Built directly on BReC-v11a (Full-Rank CharHead-8k + SWA-RoPE + Depth-2 Global-NoPE +
    Step-Invariant Contractive PARCAE + mx.checkpoint).
  - Adds Hierarchical Causal Token-Choice Routing (100% -> ~50% -> ~25%):
      * Loop 0 runs on 100% of tokens and writes the single Depth-2 Global-NoPE KV bank.
      * Router 1 causally packs only tokens with g1 >= 0.5 into a dense [B, K1, D] tensor for Loop 1.
      * Router 2 causally packs only Loop-1 tokens with g2 >= 0.5 into a dense [B, K2, D] tensor for Loop 2.
      * Recursion-Wise SWA Attention uses true original token positions for RoPE and windowing, so
        parallel training and incremental Recursion-Wise KV decode are 100% mathematically identical (<1e-5).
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
from brec.morphloop_ada import _apply_rope_dynamic_pos, _scatter_prefill_to_ring, _swa_ring_step_compiled
from brec.morphloop_v11a import NoPEGlobalBlock
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopMoRConfig:
    name: str = "morphloop-v11b-mor-7m"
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
    n_loops: int = 3           # Max recursion depth (100% -> 50% -> 25%)
    target_r2: float = 0.50    # Target fraction of tokens entering Loop 2
    target_r3: float = 0.25    # Target fraction of tokens entering Loop 3
    cap_r2: float = 0.60       # Fixed training pack capacity for Loop 2 (compile-safe)
    cap_r3: float = 0.35       # Fixed training pack capacity for Loop 3 (compile-safe)
    budget_loss_w: float = 0.25
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


def _apply_rope_pos_nd(x: mx.array, pos: mx.array, base: float = 10000.0) -> mx.array:
    """Exact MLX NeoX (traditional=False) RoPE for [B, H, T, Dh] with per-token positions pos [B, T]."""
    d_head = x.shape[-1]
    half = d_head // 2
    inv_freq = mx.exp(-math.log(base) * (mx.arange(0, half, dtype=mx.float32) * (2.0 / float(d_head))))
    angles = pos.astype(mx.float32)[:, None, :, None] * inv_freq[None, None, None, :]
    c = mx.cos(angles).astype(x.dtype)
    s = mx.sin(angles).astype(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def _causal_pack_indices(want: mx.array, cap_k: int) -> Tuple[mx.array, mx.array]:
    """
    100% Strictly Causal Fixed-Capacity Packing:
      - want: bool [B, L] (depends ONLY on token t's own state)
      - Returns order [B, K] (ascending original indices for selected tokens) & valid [B, K] bool.
      - Changing any token at t >= c NEVER alters selected tokens, order, or valid for any t < c.
    """
    B, L = want.shape
    K = min(L, max(1, int(cap_k)))
    rank = mx.cumsum(want.astype(mx.int32), axis=1) - 1
    selected = want & (rank < K)
    idx = mx.arange(L, dtype=mx.int32)[None, :]
    key = mx.where(selected, idx, mx.array(L, dtype=mx.int32) + idx)
    order = mx.stop_gradient(mx.argsort(key, axis=1)[:, :K])
    valid = mx.stop_gradient(mx.take_along_axis(selected, order, axis=1))
    return order, valid


class RecurrentCoreMoR(nn.Module):
    """Step-Invariant Contractive PARCAE Operator supporting packed Recursion-Wise SWA + Global-NoPE."""

    def __init__(self, cfg: MorphLoopMoRConfig):
        super().__init__()
        self.swa_window = cfg.swa_window
        self.rope_theta = cfg.rope_theta
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = NoPEGlobalBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.inj_proj.weight = mx.random.normal((cfg.d_model, cfg.d_model)) * 0.02
        self.decay_logit = mx.full((cfg.d_model,), 1.5)
        self.dt_logit = mx.full((cfg.d_model,), -1.5)
        self.step_scale = mx.array(1.0, dtype=mx.float32)

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(h.dtype)[None, None, :]
        dt = mx.sigmoid(self.dt_logit).astype(h.dtype)[None, None, :]
        return decay * h + dt * self.inj_proj(self.inj_norm(h0))

    def _packed_local_swa(self, x: mx.array, pos: mx.array, valid: mx.array) -> mx.array:
        B, K, D = x.shape
        blk = self.loop_local
        h = blk.norm1(x)
        q = _apply_rope_pos_nd(
            blk.q_norm(blk.q_proj(h).reshape(B, K, blk.n_heads, blk.d_head).transpose(0, 2, 1, 3)),
            pos, base=self.rope_theta,
        )
        k = _apply_rope_pos_nd(
            blk.k_norm(blk.k_proj(h).reshape(B, K, blk.n_kv_heads, blk.d_head).transpose(0, 2, 1, 3)),
            pos, base=self.rope_theta,
        )
        v = blk.v_proj(h).reshape(B, K, blk.n_kv_heads, blk.d_head).transpose(0, 2, 1, 3)

        diff = pos[:, :, None] - pos[:, None, :]
        diag = mx.eye(K, dtype=mx.bool_)[None, :, :]
        allowed = ((diff >= 0) & (diff < self.swa_window) & valid[:, None, :]) | diag
        mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))[:, None, :, :]

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.scale, mask=mask)
        g = mx.sigmoid(blk.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, K, D)
        x = x + blk.o_proj(out)
        x = x + blk.ffn(blk.norm2(x))
        return x

    def _packed_global_nope(self, x: mx.array, pos: mx.array, gk: mx.array, gv: mx.array) -> mx.array:
        B, K, D = x.shape
        L = gk.shape[2]
        blk = self.loop_global
        h = blk.norm1(x)
        q = blk.q_norm(blk.q_proj(h).reshape(B, K, blk.n_heads, blk.d_head).transpose(0, 2, 1, 3))

        k_pos = mx.arange(L, dtype=mx.int32)[None, None, :]
        allowed = k_pos <= pos[:, :, None]
        mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))[:, None, :, :]

        out = mx.fast.scaled_dot_product_attention(q, gk, gv, scale=blk.scale, mask=mask)
        g = mx.sigmoid(blk.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, K, D)
        x = x + blk.o_proj(out)
        x = x + blk.ffn(blk.norm2(x))
        return x

    def step_packed(
        self,
        h_p: mx.array,
        h0_p: mx.array,
        pos_p: mx.array,
        valid_p: mx.array,
        gk: mx.array,
        gv: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h_p, h0_p)
        h_mid = self._packed_local_swa(h_in, pos_p, valid_p)
        h_out = self._packed_global_nope(h_mid, pos_p, gk, gv)
        return h_in + self.step_scale.astype(h_p.dtype) * (h_out - h_in)


class MorphLoopMoRModel(nn.Module):
    def __init__(self, cfg: MorphLoopMoRConfig, vocab_bytes_np: np.ndarray):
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

        # Stage 2B: Depth-2 Global-NoPE KV Bank (ZERO RoPE)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        # Stage 2C: Step-Invariant Contractive PARCAE Core + Causal MoR Routers (1.5K params)
        self.rec = RecurrentCoreMoR(cfg)
        self.r_norm1 = nn.RMSNorm(cfg.d_model)
        self.router1 = nn.Linear(cfg.d_model, 1, bias=True)
        self.router1.weight = mx.random.normal((1, cfg.d_model)) * 0.02
        self.router1.bias = mx.array([0.0], dtype=mx.float32)

        self.r_norm2 = nn.RMSNorm(cfg.d_model)
        self.router2 = nn.Linear(cfg.d_model, 1, bias=True)
        self.router2.weight = mx.random.normal((1, cfg.d_model)) * 0.02
        self.router2.bias = mx.array([0.0], dtype=mx.float32)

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

    def _ckpt_step_packed(
        self, h_p: mx.array, h0_p: mx.array, pos_p: mx.array, valid_p: mx.array, gk: mx.array, gv: mx.array
    ) -> mx.array:
        def _inner(rec_params, hp, h0p, pp, vp, gki, gvi):
            self.rec.update(rec_params)
            return self.rec.step_packed(hp, h0p, pp, vp, gki, gvi)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h_p, h0_p, pos_p, valid_p, gk, gv)

    def forward_mor(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ):
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0 (100% of tokens): local SWA-RoPE -> Depth-2 Global-NoPE KV -> global NoPE read
        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask)
        gk, gv = self._build_global_kv_nope(h_mid0)
        h_out0 = self.rec.loop_global(h_mid0, pinned_kv=(gk, gv))
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        b_idx = mx.arange(B, dtype=mx.int32)[:, None]

        # ---- Loop 1 (Causal Router 1: target 50% of tokens) ----
        g1 = mx.sigmoid(self.router1(self.r_norm1(h)).squeeze(-1).astype(mx.float32))  # [B, L]
        want1 = g1 >= 0.5
        cap1 = L if full_capacity else max(1, int(math.ceil(self.cfg.cap_r2 * L)))
        ord1, val1 = _causal_pack_indices(want1, cap1)

        h1_p = h[b_idx, ord1]          # [B, K1, D]
        h0_p1 = h0[b_idx, ord1]        # [B, K1, D]
        g1_p = g1[b_idx, ord1]         # [B, K1]
        if do_ckpt:
            h2_raw = self._ckpt_step_packed(h1_p, h0_p1, ord1, val1, gk, gv)
        else:
            h2_raw = self.rec.step_packed(h1_p, h0_p1, ord1, val1, gk, gv)

        w1_gate = (g1_p * val1.astype(mx.float32)).astype(h.dtype)[:, :, None]
        delta1 = w1_gate * (h2_raw - h1_p)
        h2_p = h1_p + delta1
        h = h.at[b_idx, ord1].add(delta1)

        # ---- Loop 2 (Causal Router 2 on Loop-1 tokens: target 25% of total sequence) ----
        g2_on_p1 = mx.sigmoid(self.router2(self.r_norm2(h2_p)).squeeze(-1).astype(mx.float32))  # [B, K1]
        want2_p1 = val1 & (g2_on_p1 >= 0.5)
        cap2 = min(ord1.shape[1], L if full_capacity else max(1, int(math.ceil(self.cfg.cap_r3 * L))))
        sub2, val2 = _causal_pack_indices(want2_p1, cap2)

        pos2 = ord1[b_idx, sub2]       # [B, K2] original token positions!
        h2_p2 = h2_p[b_idx, sub2]      # [B, K2, D]
        h0_p2 = h0_p1[b_idx, sub2]     # [B, K2, D]
        g2_p2 = g2_on_p1[b_idx, sub2]  # [B, K2]
        if do_ckpt:
            h3_raw = self._ckpt_step_packed(h2_p2, h0_p2, pos2, val2, gk, gv)
        else:
            h3_raw = self.rec.step_packed(h2_p2, h0_p2, pos2, val2, gk, gv)

        w2_gate = (g2_p2 * val2.astype(mx.float32)).astype(h.dtype)[:, :, None]
        delta2 = w2_gate * (h3_raw - h2_p2)
        h = h.at[b_idx, pos2].add(delta2)

        h = self.coda(h, swa_mask=swa_mask)

        # Smooth differentiable budget loss + exact active token fractions
        prob_r2 = mx.mean(g1)
        prob_r3 = mx.sum(g2_on_p1 * val1.astype(mx.float32)) / float(B * L)
        bud_loss = (prob_r2 - self.cfg.target_r2) ** 2 + (prob_r3 - self.cfg.target_r3) ** 2
        frac_r2 = mx.sum(val1.astype(mx.float32)) / float(B * L)
        frac_r3 = mx.sum(val2.astype(mx.float32)) / float(B * L)
        return self.core_norm(h), e_eff, bud_loss, frac_r2, frac_r3

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        h, e_eff, _, _, _ = self.forward_mor(
            token_ids, e_eff=e_eff, zero_char=zero_char, zero_eid=zero_eid,
            use_checkpoint=use_checkpoint, full_capacity=full_capacity,
        )
        return h, e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, zero_char=zero_char, zero_eid=zero_eid,
            use_checkpoint=use_checkpoint, full_capacity=full_capacity,
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
        full_capacity: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        h, e_eff, bud_loss, frac_r2, frac_r3 = self.forward_mor(
            token_ids, zero_char=zero_char, zero_eid=zero_eid,
            use_checkpoint=use_checkpoint, full_capacity=full_capacity,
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

        if include_mtp and self.cfg.budget_loss_w > 0.0:
            total_loss = total_loss + self.cfg.budget_loss_w * bud_loss
        return total_loss, exact_bpb, n_bytes, frac_r2, frac_r3

    def count_parameters(self, avg_r2: Optional[float] = None, avg_r3: Optional[float] = None) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        char_head = (
            sum(v.size for _, v in tree_flatten(self.id_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.id_up.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_down.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_up.parameters()))
            + self.char_alpha.size
        )
        routers = (
            sum(v.size for _, v in tree_flatten(self.r_norm1.parameters()))
            + sum(v.size for _, v in tree_flatten(self.router1.parameters()))
            + sum(v.size for _, v in tree_flatten(self.r_norm2.parameters()))
            + sum(v.size for _, v in tree_flatten(self.router2.parameters()))
        )
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - char_head - routers - mtp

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
        return {
            "total": total,
            "char_head": char_head,
            "core": core,
            "routers": routers,
            "mtp": mtp,
            "active_core_per_tok": active_core,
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


def _rec_swa_ring_step(
    block: MorphLoopBlock,
    x: mx.array,
    ring_k: mx.array,
    ring_v: mx.array,
    ring_pos: mx.array,
    ptr: int,
    pos_arr: mx.array,
    w_idx: mx.array,
    W: int,
    base: float,
) -> Tuple[mx.array, mx.array, mx.array, mx.array, int]:
    """Exact Recursion-Wise SWA step: stores ONLY routed tokens & masks by true original token distance < W."""
    B, T, D = x.shape
    h = block.norm1(x)
    q = _apply_rope_dynamic_pos(
        block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3)),
        pos_arr, base=base,
    )
    k = _apply_rope_dynamic_pos(
        block.k_norm(block.k_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)),
        pos_arr, base=base,
    )
    v = block.v_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)

    slot = ptr % W
    is_slot = (w_idx == slot)[None, None, :, None]
    new_rk = mx.where(is_slot, k, ring_k)
    new_rv = mx.where(is_slot, v, ring_v)
    new_rpos = mx.where(w_idx == slot, pos_arr, ring_pos)

    diff = pos_arr - new_rpos
    allowed = (new_rpos >= 0) & (diff >= 0) & (diff < W)
    mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))[None, None, None, :]

    out = mx.fast.scaled_dot_product_attention(q, new_rk, new_rv, scale=block.scale, mask=mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    out = (out * g).transpose(0, 2, 1, 3).reshape(B, T, D)
    x = x + block.o_proj(out)
    x = x + block.ffn(block.norm2(x))
    return x, new_rk, new_rv, new_rpos, ptr + 1


class RecursionWiseMoREngine:
    """
    100% Bit-Exact Recursion-Wise KV Engine for MorphLoopMoRModel:
      - Zero train-test KV mismatch: Loop 1 & Loop 2 rings store ONLY tokens routed to those depths,
        indexed by true original position (matching parallel forward_mor(full_capacity=True) to <1e-5).
    """

    def __init__(self, model: MorphLoopMoRModel, global_cap: int = 1024):
        self.model = model
        self.cfg = model.cfg
        self.W = model.cfg.swa_window
        self.cap = int(global_cap)
        self.base = float(model.cfg.rope_theta)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap, dtype=mx.int32)

    def _prefill_dense_swa(self, block: MorphLoopBlock, x: mx.array, swa_mask: mx.array):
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

    def _prefill_rec_ring(self, h_in: mx.array, pos_list: List[int], gk_t: mx.array, gv_t: mx.array):
        m = self.model
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads
        rk = mx.zeros((1, n_kv, self.W, d_head), dtype=h_in.dtype)
        rv = mx.zeros((1, n_kv, self.W, d_head), dtype=h_in.dtype)
        rpos = mx.full((self.W,), -1, dtype=mx.int32)
        if not pos_list:
            return mx.zeros((1, 0, self.cfg.d_model), dtype=h_in.dtype), rk, rv, rpos, 0

        pos_mx = mx.array([pos_list], dtype=mx.int32)
        val_mx = mx.ones((1, len(pos_list)), dtype=mx.bool_)
        blk = m.rec.loop_local
        K = len(pos_list)
        hn = blk.norm1(h_in)
        q = _apply_rope_pos_nd(blk.q_norm(blk.q_proj(hn).reshape(1, K, blk.n_heads, blk.d_head).transpose(0, 2, 1, 3)), pos_mx, base=self.base)
        k = _apply_rope_pos_nd(blk.k_norm(blk.k_proj(hn).reshape(1, K, blk.n_kv_heads, blk.d_head).transpose(0, 2, 1, 3)), pos_mx, base=self.base)
        v = blk.v_proj(hn).reshape(1, K, blk.n_kv_heads, blk.d_head).transpose(0, 2, 1, 3)

        diff = pos_mx[:, :, None] - pos_mx[:, None, :]
        allowed = (diff >= 0) & (diff < self.W)
        mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))[:, None, :, :]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=blk.scale, mask=mask)
        g = mx.sigmoid(blk.attn_gate(hn)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(1, K, self.cfg.d_model)
        h_mid = h_in + blk.o_proj(out)
        h_mid = h_mid + blk.ffn(blk.norm2(h_mid))
        h_out = m.rec._packed_global_nope(h_mid, pos_mx, gk_t, gv_t)
        h_next = h_in + m.rec.step_scale.astype(h_in.dtype) * (h_out - h_in)

        # Populate circular ring with the last min(K, W) routed tokens
        start = max(0, K - self.W)
        for idx in range(start, K):
            slot = idx % self.W
            rk[:, :, slot : slot + 1, :] = k[:, :, idx : idx + 1, :]
            rv[:, :, slot : slot + 1, :] = v[:, :, idx : idx + 1, :]
            rpos[slot] = pos_list[idx]
        return h_next, rk, rv, rpos, K

    def prefill(self, token_ids: mx.array) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)
        h0, pre_k, pre_v = self._prefill_dense_swa(m.prelude, x, swa_mask)
        h_mid0, lk0, lv0 = self._prefill_dense_swa(m.rec.loop_local, h0, swa_mask)
        gk_t, gv_t = m._build_global_kv_nope(h_mid0)

        glb_k = mx.zeros((1, n_kv, self.cap, d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, n_kv, self.cap, d_head), dtype=gv_t.dtype)
        glb_k[:, :, :T, :] = gk_t
        glb_v[:, :, :T, :] = gv_t
        h_out0 = m.rec.loop_global(h_mid0, pinned_kv=(gk_t, gv_t))
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        # Loop 1 routed tokens
        g1 = mx.sigmoid(m.router1(m.r_norm1(h)).squeeze(-1).astype(mx.float32))
        mx.eval(g1)
        g1_np = np.asarray(g1[0])
        pos1 = [i for i in range(T) if g1_np[i] >= 0.5]
        if pos1:
            p1_mx = mx.array(pos1, dtype=mx.int32)
            h1_sel = h[:, p1_mx, :]
            h0_sel = h0[:, p1_mx, :]
            h_in1 = m.rec.contractive_mix(h1_sel, h0_sel)
            h2_raw, lk1, lv1, lpos1, ptr1 = self._prefill_rec_ring(h_in1, pos1, gk_t, gv_t)
            g1_sel = mx.array(g1_np[pos1], dtype=h.dtype)[None, :, None]
            delta1 = g1_sel * (h2_raw - h1_sel)
            h2_sel = h1_sel + delta1
            h = h.at[0, p1_mx].add(delta1[0])
        else:
            _, lk1, lv1, lpos1, ptr1 = self._prefill_rec_ring(h[:, :0, :], [], gk_t, gv_t)
            h2_sel, h0_sel = h[:, :0, :], h0[:, :0, :]

        # Loop 2 routed tokens (subset of Loop 1)
        if pos1:
            g2 = mx.sigmoid(m.router2(m.r_norm2(h2_sel)).squeeze(-1).astype(mx.float32))
            mx.eval(g2)
            g2_np = np.asarray(g2[0])
            sub2 = [j for j in range(len(pos1)) if g2_np[j] >= 0.5]
            pos2 = [pos1[j] for j in sub2]
        else:
            sub2, pos2 = [], []
        if pos2:
            s2_mx = mx.array(sub2, dtype=mx.int32)
            p2_mx = mx.array(pos2, dtype=mx.int32)
            h2_sub = h2_sel[:, s2_mx, :]
            h0_sub = h0_sel[:, s2_mx, :]
            h_in2 = m.rec.contractive_mix(h2_sub, h0_sub)
            h3_raw, lk2, lv2, lpos2, ptr2 = self._prefill_rec_ring(h_in2, pos2, gk_t, gv_t)
            g2_sub = mx.array(g2_np[sub2], dtype=h.dtype)[None, :, None]
            delta2 = g2_sub * (h3_raw - h2_sub)
            h = h.at[0, p2_mx].add(delta2[0])
        else:
            _, lk2, lv2, lpos2, ptr2 = self._prefill_rec_ring(h[:, :0, :], [], gk_t, gv_t)

        hc, coda_k, coda_v = self._prefill_dense_swa(m.coda, h, swa_mask)
        return m.core_norm(hc) @ self.e_eff.T, {
            "pre_k": pre_k, "pre_v": pre_v,
            "glb_k": glb_k, "glb_v": glb_v,
            "loc0_k": lk0, "loc0_v": lv0,
            "loc1_k": lk1, "loc1_v": lv1, "loc1_pos": lpos1, "loc1_ptr": ptr1,
            "loc2_k": lk2, "loc2_v": lv2, "loc2_pos": lpos2, "loc2_ptr": ptr2,
            "coda_k": coda_k, "coda_v": coda_v,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> Tuple[mx.array, int]:
        m = self.model
        pos = state["offset"]
        pos_arr = mx.array(pos, dtype=mx.int32)
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        d_head = self.cfg.d_model // self.cfg.n_heads
        n_kv = self.cfg.n_kv_heads

        x = self.e_eff[tok_arr]
        h0, state["pre_k"], state["pre_v"], _, _ = _swa_ring_step_compiled(
            m.prelude, x, state["pre_k"], state["pre_v"], pos_arr, self._w_idx, self.W, self.base
        )
        h_mid0, state["loc0_k"], state["loc0_v"], _, _ = _swa_ring_step_compiled(
            m.rec.loop_local, h0, state["loc0_k"], state["loc0_v"], pos_arr, self._w_idx, self.W, self.base
        )
        hn = m.global_kv_norm(h_mid0)
        gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3))
        gv = m.global_v_proj(hn).reshape(1, 1, n_kv, d_head).transpose(0, 2, 1, 3)
        is_g = (self._g_idx == pos_arr)[None, None, :, None]
        state["glb_k"] = mx.where(is_g, gk, state["glb_k"])
        state["glb_v"] = mx.where(is_g, gv, state["glb_v"])
        g_mask = mx.where(self._g_idx <= pos_arr, mx.array(0.0, dtype=h0.dtype), mx.array(-1e9, dtype=h0.dtype))[None, None, None, :]

        h_out0 = m.rec.loop_global.step_compiled(h_mid0, state["glb_k"], state["glb_v"], g_mask)
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
        r_used = 1

        g1 = mx.sigmoid(m.router1(m.r_norm1(h))[0, 0, 0].astype(mx.float32))
        mx.eval(g1)
        g1_v = float(g1.item())
        if g1_v >= 0.5:
            r_used = 2
            h_in1 = m.rec.contractive_mix(h, h0)
            h_mid1, state["loc1_k"], state["loc1_v"], state["loc1_pos"], state["loc1_ptr"] = _rec_swa_ring_step(
                m.rec.loop_local, h_in1, state["loc1_k"], state["loc1_v"], state["loc1_pos"],
                state["loc1_ptr"], pos_arr, self._w_idx, self.W, self.base,
            )
            h_out1 = m.rec.loop_global.step_compiled(h_mid1, state["glb_k"], state["glb_v"], g_mask)
            h2_raw = h_in1 + m.rec.step_scale.astype(h.dtype) * (h_out1 - h_in1)
            h = h + mx.array(g1_v, dtype=h.dtype) * (h2_raw - h)

            g2 = mx.sigmoid(m.router2(m.r_norm2(h))[0, 0, 0].astype(mx.float32))
            mx.eval(g2)
            g2_v = float(g2.item())
            if g2_v >= 0.5:
                r_used = 3
                h_in2 = m.rec.contractive_mix(h, h0)
                h_mid2, state["loc2_k"], state["loc2_v"], state["loc2_pos"], state["loc2_ptr"] = _rec_swa_ring_step(
                    m.rec.loop_local, h_in2, state["loc2_k"], state["loc2_v"], state["loc2_pos"],
                    state["loc2_ptr"], pos_arr, self._w_idx, self.W, self.base,
                )
                h_out2 = m.rec.loop_global.step_compiled(h_mid2, state["glb_k"], state["glb_v"], g_mask)
                h3_raw = h_in2 + m.rec.step_scale.astype(h.dtype) * (h_out2 - h_in2)
                h = h + mx.array(g2_v, dtype=h.dtype) * (h3_raw - h)

        hc, state["coda_k"], state["coda_v"], _, _ = _swa_ring_step_compiled(
            m.coda, h, state["coda_k"], state["coda_v"], pos_arr, self._w_idx, self.W, self.base
        )
        state["offset"] = pos + 1
        return (m.core_norm(hc) @ self.e_eff.T)[0, 0], r_used
