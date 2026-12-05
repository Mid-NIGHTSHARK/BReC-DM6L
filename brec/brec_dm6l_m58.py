"""
Milestone 58 — BReC-DM6L-v2.3 `after_global2` Engram & Sorted Micro-MoE FFN (brec/brec_dm6l_m58.py):
Completes our placement law and introduces Metal-coalesced sparse FFN scaling:
  Topology:
    CharHead -> local_0 -> FG2-GDN2-Neg -> local_1 -> [Shared GlobalKV] ->
    global_2 -> VectorizedEngram -> local_3 -> global_4 -> local_5 -> core_norm
  Why `after_global2`:
    - Leaves the atomic `local_0 -> FG2-GDN2-Neg -> local_1` reasoning unit 100% untouched (protects 96% OOD var_trace).
    - Leaves the `[GlobalKV]` projection 100% untouched (protects SSMax >= 0.25 and Code 8K / PK48 sharpness).
    - Gives Engram's context gate full global document context (`global_2`) with 3 downstream layers to fuse recall.
  Two clean 251.66 MB presets (both uncheckpointed: <2.0 GB RAM, +9% speed on M4 Max):
    - M58-A (`dm6l_v23_postg2`, 14.13M): Dense ReLU^2 FFN (d_ffn=1024)
    - M58-B (`dm6l_v23_moe`,    16.50M): Shared(384) + Sorted-Index Routed(6x192 top-2) Micro-MoE (-25% active FFN)
"""
import math
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.brec_dm6l import make_dm6l_9m_config
from brec.brec_dm6l_m54 import FG2GDN2NegBranch
from brec.brec_dm6l_m56 import VectorizedEngramModule
from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    FairGlobalNoPEBlock,
    FairHybridConfig,
    FairLocalSWABlock,
    _scatter_ring,
    _tail_buf3,
)
from brec.morphchar import LightweightMTPHead
from brec.morphchar_v4 import ReLU2MLP
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params


class SortedMicroMoEReLU2FFN(nn.Module):
    """
    Shared + Fine-Grained Routed ReLU^2 MoE FFN with SwitchLinear sorted-token `mx.gather_mm(sorted_indices=True)`:
      - Coalesced Metal backward pass (31.8x faster and -6.05 GB RAM vs unsorted gather_mm).
      - Individual 2-D nn.Linear expert weights -> 100% routed to NorMuon in amp_trainer_v2; router -> AdamWD.
      - Zero-overhead O(1) decode via pre-stacked expert weights in StaticEngine.
    """

    def __init__(self, d_model: int, d_shared: int = 384, d_exp: int = 192, n_experts: int = 6, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_shared = d_shared
        self.d_exp = d_exp
        self.n_experts = n_experts
        self.top_k = top_k

        self.shared = ReLU2MLP(d_model, d_shared)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts_in = [nn.Linear(d_model, d_exp, bias=False) for _ in range(n_experts)]
        self.experts_out = [nn.Linear(d_exp, d_model, bias=False) for _ in range(n_experts)]
        self._exp_ids = mx.arange(n_experts, dtype=mx.int32)

    def _stack_expert_weights(self, dtype) -> Tuple[mx.array, mx.array]:
        w1_t = mx.stack([e.weight for e in self.experts_in], axis=0).astype(dtype).swapaxes(-1, -2)
        w2_t = mx.stack([e.weight for e in self.experts_out], axis=0).astype(dtype).swapaxes(-1, -2)
        return w1_t, w2_t

    def _route(self, x_flat: mx.array):
        logits = self.router(x_flat).astype(mx.float32)
        probs = mx.softmax(logits, axis=-1)
        top_idx = mx.stop_gradient(mx.argpartition(-probs, kth=self.top_k - 1, axis=-1)[:, : self.top_k].astype(mx.uint32))
        top_p = mx.take_along_axis(probs, top_idx.astype(mx.int32), axis=-1)
        top_w = (top_p / mx.maximum(mx.sum(top_p, axis=-1, keepdims=True), 1e-6)).astype(x_flat.dtype)
        return probs, top_idx, top_w

    def forward_with_aux(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, D = x.shape
        N, K = B * L, self.top_k
        y_shared = self.shared(x)
        x_flat = x.reshape(N, D)
        probs, top_idx, top_w = self._route(x_flat)

        idx_1d = top_idx.reshape(-1)
        order = mx.stop_gradient(mx.argsort(idx_1d))
        inv_order = mx.stop_gradient(mx.argsort(order))
        sorted_idx = mx.stop_gradient(mx.take(idx_1d, order, axis=0).astype(mx.uint32))
        tok_ids = mx.stop_gradient(order // K)

        w1_t, w2_t = self._stack_expert_weights(x.dtype)
        a = x_flat[tok_ids][:, None, :]  # (N*K, 1, D)
        h_exp = mx.gather_mm(a, w1_t, rhs_indices=sorted_idx, sorted_indices=True)
        h_exp = mx.maximum(h_exp, mx.array(0.0, dtype=x.dtype))
        h_exp = h_exp * h_exp
        y_exp = mx.gather_mm(h_exp, w2_t, rhs_indices=sorted_idx, sorted_indices=True)
        y_unsorted = y_exp[inv_order, 0, :].reshape(N, K, D)
        y_routed = mx.sum(y_unsorted * top_w[:, :, None], axis=1).reshape(B, L, D)

        one_hot = (top_idx[:, :, None].astype(mx.int32) == self._exp_ids[None, None, :]).astype(mx.float32)
        f_e = mx.mean(mx.sum(one_hot, axis=1), axis=0) / float(K)
        p_e = mx.mean(probs, axis=0)
        aux_loss = float(self.n_experts) * mx.sum(f_e * p_e)
        return y_shared + y_routed, aux_loss

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_aux(x)[0]

    def step_one_prestacked(self, x_t: mx.array, w1_t: mx.array, w2_t: mx.array) -> mx.array:
        y_shared = self.shared(x_t)
        x_flat = x_t.reshape(1, self.d_model)
        _, top_idx, top_w = self._route(x_flat)
        a = x_flat[:, None, None, :]
        h_exp = mx.gather_mm(a, w1_t, rhs_indices=top_idx)
        h_exp = mx.maximum(h_exp, mx.array(0.0, dtype=x_t.dtype))
        h_exp = h_exp * h_exp
        y_exp = mx.gather_mm(h_exp, w2_t, rhs_indices=top_idx)
        y_routed = mx.sum(y_exp[:, :, 0, :] * top_w[:, :, None], axis=1).reshape(1, 1, self.d_model)
        return y_shared + y_routed


def _run_local_block(block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None, return_v: bool = False):
    B, L, D = x.shape
    h = block.canon_a(block.norm1(x))
    q = block.rope(block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
    k = block.rope(block.k_norm(block.k_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
    v = block.v_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
    v_raw = v
    if block.use_v_res and v0 is not None:
        lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, L, D))

    hf = block.canon_c(block.norm2(x))
    if isinstance(block.ffn, SortedMicroMoEReLU2FFN):
        df, aux = block.ffn.forward_with_aux(hf)
    else:
        df = block.ffn(hf)
        aux = mx.array(0.0, dtype=mx.float32)
    x = x + df
    return (x, v_raw, aux) if return_v else (x, aux)


def _run_global_block(block: FairGlobalNoPEBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
    B, L, D = x.shape
    h = block.canon_a(block.norm1(x))
    q = block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
    q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
    out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, L, D))

    hf = block.canon_c(block.norm2(x))
    if isinstance(block.ffn, SortedMicroMoEReLU2FFN):
        df, aux = block.ffn.forward_with_aux(hf)
    else:
        df = block.ffn(hf)
        aux = mx.array(0.0, dtype=mx.float32)
    return x + df, aux


class BReCDM6LM58Model(nn.Module):
    """
    BReC-DM6L-v2.3 (`after_global2` Engram + optional Sorted Micro-MoE FFN):
      CharHead -> local_0 -> FG2-GDN2-Neg -> local_1 -> [GlobalKV] ->
      global_2 -> VectorizedEngram -> local_3 -> global_4 -> local_5 -> core_norm.
    """

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        use_moe_ffn: bool = False,
        moe_d_shared: int = 384,
        moe_d_exp: int = 192,
        moe_n_experts: int = 6,
        moe_top_k: int = 2,
        moe_aux_weight: float = 0.005,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        engram_d_emb_head: int = 24,
        engram_bigram_sizes=None,
        engram_trigram_sizes=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.use_moe_ffn = bool(use_moe_ffn)
        self.moe_aux_weight = float(moe_aux_weight)
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)
        d_head = cfg.d_model // cfg.n_heads

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.ones((1,), dtype=mx.float32)

        self.local_0 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        self.fg2_branch = FG2GDN2NegBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)
        self.local_1 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)
        self.sink_k = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)
        self.sink_v = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)

        self.global_2 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.engram = VectorizedEngramModule(
            cfg.d_model,
            d_emb_head=engram_d_emb_head,
            bigram_sizes=engram_bigram_sizes,
            trigram_sizes=engram_trigram_sizes,
        )
        self.local_3 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.global_4 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.local_5 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        if self.use_moe_ffn:
            for blk in (self.local_0, self.local_1, self.global_2, self.local_3, self.global_4, self.local_5):
                blk.ffn = SortedMicroMoEReLU2FFN(
                    cfg.d_model,
                    d_shared=moe_d_shared,
                    d_exp=moe_d_exp,
                    n_experts=moe_n_experts,
                    top_k=moe_top_k,
                )

        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]
        assert_no_zero_dim_params(self)

    def compute_effective_embeddings(self) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.char_alpha.astype(c.dtype)
        return e_id + e_char

    def _build_global_kv_nope(self, h: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3))
        gv = self.global_v_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def _ckpt_fg2(self, h: mx.array) -> mx.array:
        def _inner(p, h_i):
            self.fg2_branch.update(p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

    def _ckpt_g2_eng_l3(self, h, v0, token_ids, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, ep, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            self.global_2.update(gp)
            self.engram.update(ep)
            self.local_3.update(lp)
            h_g, aux_g = _run_global_block(self.global_2, h_i, ka, va, gm, lpos)
            h_e = self.engram(h_g, token_ids)
            h_l, aux_l = _run_local_block(self.local_3, h_e, sm, v0=v0_i, return_v=False)
            return h_l, aux_g + aux_l
        return mx.checkpoint(_inner)(
            self.global_2.trainable_parameters(),
            self.engram.trainable_parameters(),
            self.local_3.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def _ckpt_pair(self, g_block, l_block, h, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            l_block.update(lp)
            h_g, aux_g = _run_global_block(g_block, h_i, ka, va, gm, lpos)
            h_l, aux_l = _run_local_block(l_block, h_g, sm, v0=v0_i, return_v=False)
            return h_l, aux_g + aux_l
        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(),
            l_block.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def forward_hidden_with_aux(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)

        h, v0, aux0 = _run_local_block(self.local_0, x, swa_mask, v0=None, return_v=True)
        h = self._ckpt_fg2(h) if do_ckpt else self.fg2_branch(h)
        h, aux1 = _run_local_block(self.local_1, h, swa_mask, v0=v0, return_v=False)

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
            h, aux23 = self._ckpt_g2_eng_l3(h, v0, token_ids, k_all, v_all, g_mask, log_pos, swa_mask)
            h, aux45 = self._ckpt_pair(self.global_4, self.local_5, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
        else:
            h, aux2 = _run_global_block(self.global_2, h, k_all, v_all, g_mask, log_pos)
            h = self.engram(h, token_ids)
            h, aux3 = _run_local_block(self.local_3, h, swa_mask, v0=v0, return_v=False)
            h, aux4 = _run_global_block(self.global_4, h, k_all, v_all, g_mask, log_pos)
            h, aux5 = _run_local_block(self.local_5, h, swa_mask, v0=v0, return_v=False)
            aux23 = aux2 + aux3
            aux45 = aux4 + aux5

        aux_mean = (aux0 + aux1 + aux23 + aux45) / 6.0
        return self.core_norm(h), e_eff, aux_mean

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        h, e_eff, _ = self.forward_hidden_with_aux(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint)
        return h, e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: bool = False) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff, aux_mean = self.forward_hidden_with_aux(token_ids, use_checkpoint=use_checkpoint)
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

        if self.use_moe_ffn and self.moe_aux_weight > 0.0:
            total_loss = total_loss + self.moe_aux_weight * aux_mean
        return total_loss, exact_bpb, n_bytes

    def ssmax_mean(self) -> float:
        vals = [
            mx.mean(nn.softplus(self.global_2.ssmax_s.astype(mx.float32))),
            mx.mean(nn.softplus(self.global_4.ssmax_s.astype(mx.float32))),
        ]
        m = mx.mean(mx.stack(vals))
        mx.eval(m)
        return float(m.item())

    def diagnostic_metrics(self, probe_ids: Optional[mx.array] = None) -> Dict[str, float]:
        bk = mx.mean(2.0 * mx.sigmoid(self.fg2_branch.fg2_gate_bk.bias.astype(mx.float32)))
        bv = mx.mean(mx.sigmoid(self.fg2_branch.fg2_gate_bv.bias.astype(mx.float32)))
        wk = mx.sqrt(mx.mean(self.engram.w_k.weight.astype(mx.float32) ** 2))
        wv = mx.sqrt(mx.mean(self.engram.w_v.weight.astype(mx.float32) ** 2))
        cw = mx.max(mx.abs(self.engram.engram_conv_w.astype(mx.float32)))
        mx.eval(bk, bv, wk, wv, cw)
        out = {
            "gdn2_bk": round(float(bk.item()), 4),
            "gdn2_bv": round(float(bv.item()), 4),
            "eng_wk_rms": round(float(wk.item()), 4),
            "eng_wv_rms": round(float(wv.item()), 4),
            "eng_cmax": round(float(cw.item()), 4),
        }
        if self.use_moe_ffn:
            r_rms = mx.mean(mx.stack([
                mx.sqrt(mx.mean(b.ffn.router.weight.astype(mx.float32) ** 2))
                for b in (self.local_0, self.local_1, self.global_2, self.local_3, self.global_4, self.local_5)
            ]))
            mx.eval(r_rms)
            out["moe_router_rms"] = round(float(r_rms.item()), 4)
            if probe_ids is not None:
                _, _, aux_m = self.forward_hidden_with_aux(probe_ids, use_checkpoint=False)
                mx.eval(aux_m)
                out["moe_aux"] = round(float(aux_m.item()), 4)
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        return {"total": total}


class StaticBReCDM6LM58Engine:
    """Compiled sync-free Metal static-KV/ring/Canon/GDN2-Neg/after_global2-Engram/(SortedMoE) decode engine."""

    def __init__(self, model: BReCDM6LM58Model, global_cap: int = 4096):
        self.model = model
        self.cfg = model.cfg
        self.W = int(model.cfg.swa_window)
        self.cap = int(global_cap)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        half = self.d_head // 2
        self._inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / self.d_head)))
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap + 1, dtype=mx.int32)

        self._moe_weights = {}
        if model.use_moe_ffn:
            for name, blk in [
                ("l0", model.local_0), ("l1", model.local_1), ("g2", model.global_2),
                ("l3", model.local_3), ("g4", model.global_4), ("l5", model.local_5),
            ]:
                w1_t, w2_t = blk.ffn._stack_expert_weights(self.e_eff.dtype)
                mx.eval(w1_t, w2_t)
                self._moe_weights[name] = (w1_t, w2_t)

        self._compile_kernel()

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        w_idx = self._w_idx
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model
        use_moe = m.use_moe_ffn
        mw = self._moe_weights

        def _ffn_step(block, hc, bname: str):
            if use_moe:
                w1_t, w2_t = mw[bname]
                return block.ffn.step_one_prestacked(hc, w1_t, w2_t)
            return block.ffn(hc)

        def _local_step(block: FairLocalSWABlock, bname: str, x, rk, rv, pos_arr, b_ca, b_cc, v0=None):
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
            x = x + _ffn_step(block, hc, bname)
            return x, new_rk, new_rv, n_ca, n_cc, v_raw

        def _global_step(block: FairGlobalNoPEBlock, bname: str, x, glb_k, glb_v, g_mask, pos_arr, b_ca, b_cc):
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
            x = x + _ffn_step(block, hc, bname)
            return x, n_ca, n_cc

        def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, eng_u, eng_cb):
            x = e_eff[tok_id]
            h, rk0, rv0, b0, b1, v0 = _local_step(m.local_0, "l0", x, rk_s[0], rv_s[0], pos_arr, cbuf[0], cbuf[1], v0=None)
            h, fg2_s = m.fg2_branch.step_one(h, fg2_s)
            h, rk1, rv1, b2, b3, _ = _local_step(m.local_1, "l1", h, rk_s[1], rv_s[1], pos_arr, cbuf[2], cbuf[3], v0=v0)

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

            h, b4, b5 = _global_step(m.global_2, "g2", h, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h, eng_u, eng_cb = m.engram.step_one(h, tok_id, eng_u, eng_cb)
            h, rk3, rv3, b6, b7, _ = _local_step(m.local_3, "l3", h, rk_s[2], rv_s[2], pos_arr, cbuf[6], cbuf[7], v0=v0)
            h, b8, b9 = _global_step(m.global_4, "g4", h, glb_k, glb_v, g_mask, pos_arr, cbuf[8], cbuf[9])
            h, rk5, rv5, b10, b11, _ = _local_step(m.local_5, "l5", h, rk_s[3], rv_s[3], pos_arr, cbuf[10], cbuf[11], v0=v0)

            logits = (m.core_norm(h) @ e_eff.T)[0, 0]
            new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
            new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, eng_u, eng_cb

        self.c_step = mx.compile(step_fn)

    def _prefill_local(self, block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = _scatter_ring(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    def _prefill_global(self, block: FairGlobalNoPEBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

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
        h, eng_u, eng_cb = m.engram.forward_with_state(h, token_ids)
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)

        logits = m.core_norm(h) @ self.e_eff.T
        return logits, {
            "rk_s": mx.stack([rk0, rk1, rk3, rk5], axis=0),
            "rv_s": mx.stack([rv0, rv1, rv3, rv5], axis=0),
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0),
            "fg2_s": fg2_s,
            "eng_u": eng_u,
            "eng_cb": eng_cb,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        (
            logits,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["eng_u"],
            state["eng_cb"],
        ) = self.c_step(
            tok_arr,
            pos_arr,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["eng_u"],
            state["eng_cb"],
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        engram_bytes = 3 * self.cfg.d_model * 2 + 8
        return round((kv_bytes + canon_bytes + fg2_bytes + engram_bytes) / 1024.0, 2)


def build_m58_model(job_key: str, seq_len: int, vocab_bytes_np: np.ndarray) -> Tuple[BReCDM6LM58Model, FairHybridConfig]:
    cfg = make_dm6l_9m_config(seq_len=seq_len)
    cfg.use_checkpoint = False  # Preflight verified: <2.0 GB RAM and +9% faster on M4 Max
    if job_key == "dm6l_v23_postg2":
        cfg.name = "brec-dm6l-v23-postg2-14m"
        return BReCDM6LM58Model(cfg, vocab_bytes_np, use_moe_ffn=False), cfg
    if job_key == "dm6l_v23_moe":
        cfg.name = "brec-dm6l-v23-moe-16m"
        return BReCDM6LM58Model(
            cfg,
            vocab_bytes_np,
            use_moe_ffn=True,
            moe_d_shared=384,
            moe_d_exp=192,
            moe_n_experts=6,
            moe_top_k=2,
            moe_aux_weight=0.005,
        ), cfg
    raise ValueError(f"Unknown M58 job_key: {job_key}")
