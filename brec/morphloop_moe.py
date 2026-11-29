"""
BReC-v10 (MorphLoop-MoE-8M): Loop-Conditioned Recurrent Sparse Micro-MoE.
  - Keeps every proven BReC-v9.1 component: mc8k_v3, Full-Rank Folded CharHead-8k (1.78M),
    3:1 SWA-128 + 1 Pinned Global KV bank (~0.24x KV @ 4 KB, ~0.19x @ 8 KB), R=3 recurrence, Soft-MTP.
  - Replaces dense 1024 FFNs in loop_local & loop_global with Top-2 of 8 ReLU^2 Experts (d_exp=256)
    plus Loop-Conditioned Routing (router(x) + loop_router_bias[r]):
      * Cuts active FFN compute by 44% (512 vs 1024 active channels; 6.51M active core/tok vs B0's 12.59M).
      * Doubles recurrent FFN capacity (3.15M vs 1.57M) while allowing Loop 1/2/3 to specialize experts.
      * Keeps each expert as a standalone 2D ReLU2MLP so Muon orthogonalizes every expert cleanly.
      * Uses Metal-accelerated sorted mx.gather_mm for training/prefill and unsorted gather_mm for decode.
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
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopMoEConfig:
    name: str = "morphloop-moe-8m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2        # d_head = 64
    d_ffn_edge: int = 768      # Lean dense ReLU^2 for Prelude & Coda
    n_experts: int = 8         # 8 ReLU^2 micro-experts per recurrent block
    top_k: int = 2             # Top-2 active => 512 active channels (0.50x dense 1024 FLOPs!)
    d_expert: int = 256
    aux_loss_weight: float = 0.01
    z_loss_weight: float = 1e-4
    swa_window: int = 128
    n_loops: int = 3           # R=3 => 8 effective layers
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v3"


class SparseReLU2MoE(nn.Module):
    """Loop-Conditioned Top-K Sparse ReLU^2 Micro-MoE with standalone 2D experts for Muon."""

    def __init__(
        self,
        d_model: int,
        d_expert: int,
        n_experts: int = 8,
        top_k: int = 2,
        n_loops: int = 3,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_expert = d_expert
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_loops = n_loops

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.router.weight = mx.random.normal((n_experts, d_model)) * 0.02
        self.loop_router_bias = mx.zeros((n_loops, n_experts))

        self.experts = [ReLU2MLP(d_model, d_expert) for _ in range(n_experts)]
        if resid_scale != 1.0:
            for exp in self.experts:
                exp.w_down.weight = exp.w_down.weight * resid_scale

    def stack_expert_weights(self) -> Tuple[mx.array, mx.array]:
        w_up = mx.stack([e.w_up.weight.T for e in self.experts], axis=0)      # [E, D, d_exp]
        w_down = mx.stack([e.w_down.weight.T for e in self.experts], axis=0)  # [E, d_exp, D]
        return w_up, w_down

    def __call__(
        self,
        x: mx.array,
        loop_idx: int = 0,
        stacked_weights: Optional[Tuple[mx.array, mx.array]] = None,
        return_aux: bool = False,
    ):
        B, L, D = x.shape
        N = B * L
        K = self.top_k
        E = self.n_experts
        r_idx = min(loop_idx, self.n_loops - 1)

        x_flat = x.reshape(N, D)
        logits = self.router(x_flat) + self.loop_router_bias[r_idx].astype(x.dtype)[None, :]
        logits_f32 = logits.astype(mx.float32)
        probs = mx.softmax(logits_f32, axis=-1)

        # Exact Top-K selection via argpartition on negated probabilities
        inds = mx.stop_gradient(mx.argpartition(-probs, kth=K - 1, axis=-1)[:, :K])
        top_p = mx.take_along_axis(probs, inds, axis=-1)
        scores = (top_p / mx.maximum(mx.sum(top_p, axis=-1, keepdims=True), 1e-6)).astype(x.dtype)

        if stacked_weights is None:
            w_up, w_down = self.stack_expert_weights()
        else:
            w_up, w_down = stacked_weights

        if N > 16:
            inds_flat = inds.reshape(-1)
            order = mx.argsort(inds_flat)
            inv_order = mx.argsort(order)
            sorted_inds = inds_flat[order]
            tok_idx = order // K

            x_s = x_flat[tok_idx][:, None, :]
            h = mx.gather_mm(x_s, w_up, rhs_indices=sorted_inds, sorted_indices=True)
            h = mx.square(nn.relu(h))
            y_s = mx.gather_mm(h, w_down, rhs_indices=sorted_inds, sorted_indices=True)
            y = y_s[inv_order, 0, :].reshape(N, K, D)
        else:
            x_u = x_flat[:, None, None, :]
            h = mx.gather_mm(x_u, w_up, rhs_indices=inds, sorted_indices=False)
            h = mx.square(nn.relu(h))
            y_u = mx.gather_mm(h, w_down, rhs_indices=inds, sorted_indices=False)
            y = y_u[:, :, 0, :]

        out = mx.sum(y * scores[:, :, None], axis=1).reshape(B, L, D)

        if not return_aux:
            return out

        eye = mx.eye(E, dtype=mx.float32)
        counts = mx.sum(eye[inds], axis=(0, 1))
        frac = counts / mx.maximum(mx.sum(counts), 1.0)
        mean_p = mx.mean(probs, axis=0)
        aux_loss = float(E) * mx.sum(mean_p * mx.stop_gradient(frac))
        z_loss = mx.mean(mx.square(mx.logsumexp(logits_f32, axis=-1)))
        return out, aux_loss, z_loss, inds.reshape(B, L, K)


class MorphLoopMoEBlock(nn.Module):
    """QKNorm + Per-Head Attention Gate + Loop-Conditioned Sparse ReLU^2 MoE."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_expert: int,
        n_experts: int = 8,
        top_k: int = 2,
        n_loops: int = 3,
        is_pinned_global: bool = False,
        rope_theta: float = 10000.0,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.is_pinned_global = is_pinned_global

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        if not is_pinned_global:
            self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.k_norm = nn.RMSNorm(self.d_head)
        else:
            self.k_proj = None
            self.v_proj = None
            self.k_norm = None

        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)

        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.rope = nn.RoPE(self.d_head, traditional=False, base=rope_theta)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SparseReLU2MoE(
            d_model, d_expert, n_experts=n_experts, top_k=top_k, n_loops=n_loops, resid_scale=resid_scale
        )
        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale

    def __call__(
        self,
        x: mx.array,
        loop_idx: int = 0,
        pinned_kv: Optional[Tuple[mx.array, mx.array]] = None,
        swa_mask: Optional[mx.array] = None,
        stacked_weights: Optional[Tuple[mx.array, mx.array]] = None,
        return_aux: bool = False,
    ):
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.rope(self.q_norm(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)))

        if not self.is_pinned_global:
            k = self.rope(self.k_norm(self.k_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)))
            v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            mask = swa_mask if swa_mask is not None else "causal"
        else:
            assert pinned_kv is not None
            k, v = pinned_kv
            mask = "causal"

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)

        if return_aux:
            ff_out, aux_l, z_l, inds = self.ffn(
                self.norm2(x), loop_idx=loop_idx, stacked_weights=stacked_weights, return_aux=True
            )
            return x + ff_out, aux_l, z_l, inds
        x = x + self.ffn(self.norm2(x), loop_idx=loop_idx, stacked_weights=stacked_weights, return_aux=False)
        return x

    def forward_kv_step(
        self,
        x: mx.array,
        offset: int,
        window: int,
        loop_idx: int = 0,
        local_cache: Optional[Tuple[mx.array, mx.array]] = None,
        pinned_kv: Optional[Tuple[mx.array, mx.array]] = None,
        stacked_weights: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.rope(
            self.q_norm(self.q_proj(h).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)),
            offset=offset,
        )

        if not self.is_pinned_global:
            k = self.rope(
                self.k_norm(self.k_proj(h).reshape(B, T, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)),
                offset=offset,
            )
            v = self.v_proj(h).reshape(B, T, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            if local_cache is not None:
                k = mx.concatenate([local_cache[0], k], axis=2)
                v = mx.concatenate([local_cache[1], v], axis=2)

            if T == 1:
                mask = None
            else:
                k_len = k.shape[2]
                q_pos = mx.arange(k_len - T, k_len, dtype=mx.int32)[:, None]
                k_pos = mx.arange(k_len, dtype=mx.int32)[None, :]
                diff = q_pos - k_pos
                allowed = (diff >= 0) & (diff < window)
                mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), mx.array(-1e9, dtype=q.dtype))[None, None, :, :]

            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            keep = max(1, window - 1)
            new_local_cache = (k[:, :, -keep:, :], v[:, :, -keep:, :])
        else:
            assert pinned_kv is not None
            k, v = pinned_kv
            mask = "causal" if T > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            new_local_cache = None

        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x), loop_idx=loop_idx, stacked_weights=stacked_weights, return_aux=False)
        return x, new_local_cache


class MorphLoopMoEModel(nn.Module):
    def __init__(self, cfg: MorphLoopMoEConfig, vocab_bytes_np: np.ndarray):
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

        # Stage 2A: Lean Prelude (SWA-128, dense d_ffn_edge)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_edge, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Single Pinned Global KV Bank
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_rope = nn.RoPE(d_head, traditional=False, base=cfg.rope_theta)

        # Stage 2C: Weight-Tied Recurrent Sparse Micro-MoE Core (R=3)
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopMoEBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads,
            d_expert=cfg.d_expert, n_experts=cfg.n_experts, top_k=cfg.top_k, n_loops=cfg.n_loops,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = MorphLoopMoEBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads,
            d_expert=cfg.d_expert, n_experts=cfg.n_experts, top_k=cfg.top_k, n_loops=cfg.n_loops,
            is_pinned_global=True, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_emb = mx.zeros((cfg.n_loops, cfg.d_model))
        self.loop_inj_gate = mx.zeros((cfg.n_loops,))
        self.loop_step_scale = mx.ones((cfg.n_loops,))

        # Stage 2D: Lean Coda (SWA-128, dense d_ffn_edge)
        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn_edge, is_pinned_global=False, rope_theta=cfg.rope_theta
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

    def _build_global_kv(self, h0: mx.array, offset: int = 0) -> Tuple[mx.array, mx.array]:
        B, T, _ = h0.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h0)
        k = self.global_rope(
            self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)),
            offset=offset,
        )
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        return k, v

    def forward_with_aux(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        collect_inds: bool = False,
    ):
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)
        global_kv = self._build_global_kv(h0, offset=0)

        # Stack each recurrent MoE block's expert tensors once per forward pass
        sw_local = self.loop_local.ffn.stack_expert_weights()
        sw_global = self.loop_global.ffn.stack_expert_weights()

        h = h0
        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        aux_sum = mx.array(0.0, dtype=mx.float32)
        z_sum = mx.array(0.0, dtype=mx.float32)
        local_inds_all: List[mx.array] = []
        global_inds_all: List[mx.array] = []

        for r in range(n_loops):
            r_idx = min(r, self.cfg.n_loops - 1)
            if r > 0:
                h = h + self.loop_inj_gate[r_idx].astype(h.dtype) * h0
            h_in = h + self.loop_emb[r_idx].astype(h.dtype)[None, None, :]
            h_mid, a1, z1, i1 = self.loop_local(
                h_in, loop_idx=r_idx, swa_mask=swa_mask, stacked_weights=sw_local, return_aux=True
            )
            h_out, a2, z2, i2 = self.loop_global(
                h_mid, loop_idx=r_idx, pinned_kv=global_kv, stacked_weights=sw_global, return_aux=True
            )
            h = h_in + self.loop_step_scale[r_idx].astype(h.dtype) * (h_out - h_in)
            aux_sum = aux_sum + a1 + a2
            z_sum = z_sum + z1 + z2
            if collect_inds:
                local_inds_all.append(i1)
                global_inds_all.append(i2)

        h = self.coda(h, swa_mask=swa_mask)
        denom = float(max(1, 2 * n_loops))
        mean_aux = aux_sum / denom
        mean_z = z_sum / denom
        if collect_inds:
            return self.core_norm(h), e_eff, mean_aux, mean_z, local_inds_all, global_inds_all
        return self.core_norm(h), e_eff, mean_aux, mean_z

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        h, e_eff, _, _ = self.forward_with_aux(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid
        )
        return h, e_eff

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
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff, mean_aux, mean_z = self.forward_with_aux(
            token_ids, n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid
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

        if include_mtp:
            total_loss = total_loss + self.cfg.aux_loss_weight * mean_aux + self.cfg.z_loss_weight * mean_z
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
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - char_head - mtp

        # Active core parameters executed per token (R=3, Top-K of E experts)
        pre_p = sum(v.size for _, v in tree_flatten(self.prelude.parameters()))
        coda_p = sum(v.size for _, v in tree_flatten(self.coda.parameters()))
        gkv_p = (
            sum(v.size for _, v in tree_flatten(self.global_kv_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_v_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.global_k_norm.parameters()))
        )
        one_exp = sum(v.size for _, v in tree_flatten(self.loop_local.ffn.experts[0].parameters()))
        all_exp = self.cfg.n_experts * one_exp
        loc_act = (sum(v.size for _, v in tree_flatten(self.loop_local.parameters())) - all_exp) + self.cfg.top_k * one_exp
        glb_act = (sum(v.size for _, v in tree_flatten(self.loop_global.parameters())) - all_exp) + self.cfg.top_k * one_exp
        active_core = pre_p + gkv_p + self.cfg.n_loops * (loc_act + glb_act) + coda_p

        return {
            "total": total,
            "char_head": char_head,
            "core": core,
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


def step_morphloop_moe_kv(
    model: MorphLoopMoEModel,
    e_eff: mx.array,
    token_ids: mx.array,
    cache: Optional[Dict[str, Any]] = None,
    offset: int = 0,
    sw_local: Optional[Tuple[mx.array, mx.array]] = None,
    sw_global: Optional[Tuple[mx.array, mx.array]] = None,
) -> Tuple[mx.array, Dict[str, Any]]:
    W = model.cfg.swa_window
    R = model.cfg.n_loops
    if cache is None:
        cache = {"prelude": None, "global": None, "loop_local": [None] * R, "coda": None}
    if sw_local is None:
        sw_local = model.loop_local.ffn.stack_expert_weights()
    if sw_global is None:
        sw_global = model.loop_global.ffn.stack_expert_weights()

    x = e_eff[token_ids]
    h0, new_pre = model.prelude.forward_kv_step(x, offset=offset, window=W, local_cache=cache["prelude"])

    gk, gv = model._build_global_kv(h0, offset=offset)
    if cache["global"] is not None:
        gk = mx.concatenate([cache["global"][0], gk], axis=2)
        gv = mx.concatenate([cache["global"][1], gv], axis=2)
    new_global = (gk, gv)

    h = h0
    new_loop_caches: List[Tuple[mx.array, mx.array]] = []
    for r in range(R):
        if r > 0:
            h = h + model.loop_inj_gate[r].astype(h.dtype) * h0
        h_in = h + model.loop_emb[r].astype(h.dtype)[None, None, :]
        h_mid, lc = model.loop_local.forward_kv_step(
            h_in, offset=offset, window=W, loop_idx=r, local_cache=cache["loop_local"][r], stacked_weights=sw_local
        )
        new_loop_caches.append(lc)
        h_out, _ = model.loop_global.forward_kv_step(
            h_mid, offset=offset, window=W, loop_idx=r, pinned_kv=new_global, stacked_weights=sw_global
        )
        h = h_in + model.loop_step_scale[r].astype(h.dtype) * (h_out - h_in)

    h, new_coda = model.coda.forward_kv_step(h, offset=offset, window=W, local_cache=cache["coda"])
    return model.core_norm(h), {
        "prelude": new_pre,
        "global": new_global,
        "loop_local": new_loop_caches,
        "coda": new_coda,
    }


def measure_moe_kv_fp16_kb(cache: Dict[str, Any]) -> float:
    tensors = [cache["prelude"], cache["global"], cache["coda"], *cache["loop_local"]]
    total_b = 0
    for k, v in tensors:
        b = k.nbytes + v.nbytes
        total_b += (b // 2) if k.dtype == mx.float32 else b
    return round(total_b / 1024.0, 2)


def generate_morphloop_moe_kv_cached(
    model: MorphLoopMoEModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_bytes: int = 256,
    stop_char: str = "",
) -> Tuple[str, Dict[str, float]]:
    e_eff = model.compute_effective_embeddings()
    sw_local = model.loop_local.ffn.stack_expert_weights()
    sw_global = model.loop_global.ffn.stack_expert_weights()
    mx.eval(e_eff, sw_local, sw_global)

    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        prompt_ids = [0]

    t_pre0 = time.perf_counter()
    h, cache = step_morphloop_moe_kv(
        model, e_eff, mx.array(prompt_ids, dtype=mx.int32)[None, :],
        cache=None, offset=0, sw_local=sw_local, sw_global=sw_global,
    )
    nxt = int(mx.argmax((h[:, -1, :] @ e_eff.T)[0]).item())
    mx.eval(cache["global"], cache["coda"])
    prefill_ms = 1000.0 * (time.perf_counter() - t_pre0)

    offset = len(prompt_ids)
    gen_bytes = bytearray()
    toks_emitted = 0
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
    while not stopped:
        h, cache = step_morphloop_moe_kv(
            model, e_eff, mx.array([[nxt]], dtype=mx.int32),
            cache=cache, offset=offset, sw_local=sw_local, sw_global=sw_global,
        )
        nxt = int(mx.argmax((h[:, -1, :] @ e_eff.T)[0]).item())
        offset += 1
        stopped = _consume(nxt)
    mx.eval(cache["global"], cache["coda"])
    decode_sec = max(1e-6, time.perf_counter() - t_dec0)

    n_bytes = len(gen_bytes[:max_new_bytes])
    return bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace"), {
        "prompt_tokens": float(len(prompt_ids)),
        "bytes_generated": float(n_bytes),
        "tokens_emitted": float(toks_emitted),
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(1000.0 * decode_sec, 2),
        "ms_per_byte": round(1000.0 * decode_sec / max(1, n_bytes), 3),
        "decode_bytes_per_sec": round(n_bytes / decode_sec, 1),
        "kv_fp16_kb": measure_moe_kv_fp16_kb(cache),
    }
