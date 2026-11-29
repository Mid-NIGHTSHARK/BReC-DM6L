"""
BReC-v13 (Production Fusion of M28 Winners + Compiled StaticV13Engine):
  - Hoisted SSMax + 1 Learned Attention Sink inside Depth-2 Global-NoPE (M26B / M27).
  - 16-Byte Full-Rank Folded CharHead-8k (0 decode cost via E_eff).
  - Canon-k4 Residual Depthwise Causal Convs + Cross-Layer V0 Value Residuals (M28 Lab B).
  - Exact 1/R Recurrent Residual Scaling for Progressive R=1->2->3 Curriculum (M28 Lab A).
  - StaticV13Engine: Compiled Sync-Free Fused R=2 & Fused R=3 Decode with 36 KB Canon-k4
    shift buffers and ZERO extra KV-cache bytes for V0.
"""
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import LightweightMTPHead, byte_level_token_to_bytes
from brec.morphloop import make_swa_mask
from brec.morphloop_ada import _scatter_prefill_to_ring
from brec.morphloop_v13_lab import (
    CausalCanonK4,
    MorphLoopCanonVResBlock,
    NoPEGlobalSSMaxSinkCanonBlock,
)
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopV13Config:
    name: str = "brec-v13-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 16
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6           # d_head = 64
    n_kv_heads: int = 2        # 4 for 18M
    d_ffn: int = 1024
    swa_window: int = 128
    n_loops: int = 3           # Default eval depth (supports R=1..6 cleanly)
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


def make_v13_18m_config(seq_len: int = 736) -> MorphLoopV13Config:
    return MorphLoopV13Config(
        name="brec-v13-18m",
        char_hidden=320,
        id_rank=320,
        d_model=640,
        n_heads=10,
        n_kv_heads=4,          # 256-dim global KV bandwidth at 18M
        d_ffn=1920,
        seq_len=seq_len,
    )


def _canon_tail_buf(h: mx.array) -> mx.array:
    """Returns trailing 3 tokens [h[T-3], h[T-2], h[T-1]] (zero-padded if T<3) for Canon-k4 decode."""
    return mx.pad(h, [(0, 0), (3, 0), (0, 0)])[:, -3:, :]


def _canon_step(canon: CausalCanonK4, x_t: mx.array, buf: mx.array) -> Tuple[mx.array, mx.array]:
    """Exact 1-token causal Canon-k4 step: x_t (1,1,D), buf (1,3,D) -> y_t (1,1,D), new_buf (1,3,D)."""
    w = canon.w.astype(x_t.dtype)
    y_t = (
        x_t
        + x_t * w[0]
        + buf[:, 2:3, :] * w[1]
        + buf[:, 1:2, :] * w[2]
        + buf[:, 0:1, :] * w[3]
    )
    new_buf = mx.concatenate([buf[:, 1:, :], x_t], axis=1)
    return y_t, new_buf


class RecurrentCoreV13(nn.Module):
    """Step-Invariant Contractive PARCAE + 1/R Scaling + Canon-k4 + V0 Residual + Hoisted SSMax-Sink."""

    def __init__(self, cfg: MorphLoopV13Config):
        super().__init__()
        r_scale = 1.0 / float(max(1, cfg.n_loops))  # Exact 1/R recurrent residual scaling (Lab A)
        self.loop_local = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, resid_scale=r_scale, use_v_res=True,
        )
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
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

    def step_later_hoisted(
        self,
        h: mx.array,
        h0: mx.array,
        v0: mx.array,
        k_all: mx.array,
        v_all: mx.array,
        g_mask: mx.array,
        log_pos: mx.array,
        swa_mask: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class MorphLoopV13Model(nn.Module):
    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray):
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

        # Stage 2A: Prelude (SWA-128 RoPE + Canon-k4, emits V0)
        self.prelude = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, use_v_res=False,
        )

        # Stage 2B: Depth-2 Global-NoPE KV Bank (with V0 Value Residual)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)

        # Stage 2C: Recurrent Core (1/R PARCAE + Canon-k4 + V0 + Hoisted SSMax-Sink)
        self.rec = RecurrentCoreV13(cfg)

        # Stage 2D: Coda (SWA-128 RoPE + Canon-k4 + V0)
        self.coda = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, use_v_res=True,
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

    def _build_global_kv_nope(self, h_src: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3))
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0
        return k, v

    def _ckpt_step_later(self, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(rec_params, h_in, h0_in, v0_in, ka, va, gm, lp, sm):
            self.rec.update(rec_params)
            return self.rec.step_later_hoisted(h_in, h0_in, v0_in, ka, va, gm, lp, sm)
        return mx.checkpoint(_inner)(
            self.rec.trainable_parameters(), h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask
        )

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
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
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for _ in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)

        h = self.coda(h, swa_mask=swa_mask, v0=v0)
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
        ce_ntp = nn.losses.cross_entropy(h[:, :-1, :] @ e_eff.T, targets, reduction="none").astype(mx.float32)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = mx.sum(ce_ntp) / (n_bytes * math.log(2.0))

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    total_loss = total_loss + per_w * nn.losses.cross_entropy(
                        head(h[:, :-shift, :]) @ e_eff.T, token_ids[:, shift:], reduction="mean"
                    ).astype(mx.float32)
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        return {"total": total}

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


def _swa_ring_step_v13(
    block: MorphLoopCanonVResBlock,
    x: mx.array,
    k_ring: mx.array,
    v_ring: mx.array,
    pos_arr: mx.array,
    w_idx: mx.array,
    W: int,
    base: float,
    ca_buf: mx.array,
    cc_buf: mx.array,
    v0: Optional[mx.array] = None,
):
    h, new_ca = _canon_step(block.canon_a, block.norm1(x), ca_buf)
    q = block.q_norm(block.q_proj(h).reshape(1, 1, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
    k = block.k_norm(block.k_proj(h).reshape(1, 1, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3))
    q = mx.fast.rope(q, block.d_head, traditional=False, base=base, scale=1.0, offset=pos_arr)
    k = mx.fast.rope(k, block.d_head, traditional=False, base=base, scale=1.0, offset=pos_arr)
    v = block.v_proj(h).reshape(1, 1, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
    v_raw = v
    if block.use_v_res and v0 is not None:
        lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0

    slot = pos_arr % W
    is_slot = (w_idx == slot)[None, None, :, None]
    new_k = mx.where(is_slot, k, k_ring)
    new_v = mx.where(is_slot, v, v_ring)

    valid_len = mx.minimum(pos_arr + 1, W)
    zero = mx.array(0.0, dtype=x.dtype)
    neg = mx.array(-1e9, dtype=x.dtype)
    mask = mx.where(w_idx < valid_len, zero, neg)[None, None, None, :]

    out = mx.fast.scaled_dot_product_attention(q, new_k, new_v, scale=block.scale, mask=mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    out = (out * g).transpose(0, 2, 1, 3).reshape(1, 1, block.d_model)
    x = x + block.o_proj(out)

    h2, new_cc = _canon_step(block.canon_c, block.norm2(x), cc_buf)
    x = x + block.ffn(h2)
    return x, new_k, new_v, new_ca, new_cc, v_raw


def _global_step_v13(
    block: NoPEGlobalSSMaxSinkCanonBlock,
    x: mx.array,
    glb_k: mx.array,
    glb_v: mx.array,
    g_mask: mx.array,
    pos_arr: mx.array,
    ca_buf: mx.array,
    cc_buf: mx.array,
):
    h, new_ca = _canon_step(block.canon_a, block.norm1(x), ca_buf)
    q = block.q_norm(block.q_proj(h).reshape(1, 1, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
    q = q * (1.0 + nn.softplus(block.ssmax_s) * mx.log1p(pos_arr.astype(mx.float32) / 128.0)).astype(q.dtype)
    out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=block.scale, mask=g_mask)
    g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
    out = (out * g).transpose(0, 2, 1, 3).reshape(1, 1, block.d_model)
    x = x + block.o_proj(out)

    h2, new_cc = _canon_step(block.canon_c, block.norm2(x), cc_buf)
    return x + block.ffn(h2), new_ca, new_cc


class StaticV13Engine:
    """
    Compiled SWA-RoPE Ring + Depth-2 SSMax-Sink Global-NoPE + Canon-k4 + V0 Residual Engine.
      - Packs all Canon-k4 3-token shift buffers into one static tensor (N_buf, 1, 3, D) (~36 KB total).
      - V0 is computed on-the-fly from Prelude and mixed directly into KV (ZERO extra KV bytes!).
      - Pre-compiles sync-free Fused R=2 & Fused R=3 kernels for Apple Silicon M4 Max.
    """

    def __init__(self, model: MorphLoopV13Model, global_cap: int = 1024):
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

        def _run_later(h, h0, v0, glb_k, glb_v, g_mask, loc_k, loc_v, pos_arr, b_lca, b_lcc, b_gca, b_gcc):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, new_lk, new_lv, n_lca, n_lcc, _ = _swa_ring_step_v13(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base, b_lca, b_lcc, v0=v0
            )
            h_out, n_gca, n_gcc = _global_step_v13(
                m.rec.loop_global, h_mid, glb_k, glb_v, g_mask, pos_arr, b_gca, b_gcc
            )
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv, n_lca, n_lcc, n_gca, n_gcc

        def fused_r2(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, cbuf):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later(h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9])
            hc, coda_k, coda_v, b10, b11, _ = _swa_ring_step_v13(m.coda, h2, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[10], cbuf[11], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, coda_k, coda_v, new_cbuf

        def fused_r3(tok_id, pos_arr, pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, cbuf):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, b0, b1, v0 = _swa_ring_step_v13(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base, cbuf[0], cbuf[1], v0=None)
            h_mid0, loc0_k, loc0_v, b2, b3, _ = _swa_ring_step_v13(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base, cbuf[2], cbuf[3], v0=v0)
            glb_k, glb_v, g_mask = _update_global_nope_sink(h_mid0, v0, glb_k, glb_v, pos_arr)
            h_out0, b4, b5 = _global_step_v13(m.rec.loop_global, h_mid0, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, b6, b7, b8, b9 = _run_later(h1, h0, v0, glb_k, glb_v, g_mask, loc1_k, loc1_v, pos_arr, cbuf[6], cbuf[7], cbuf[8], cbuf[9])
            h3, loc2_k, loc2_v, b10, b11, b12, b13 = _run_later(h2, h0, v0, glb_k, glb_v, g_mask, loc2_k, loc2_v, pos_arr, cbuf[10], cbuf[11], cbuf[12], cbuf[13])
            hc, coda_k, coda_v, b14, b15, _ = _swa_ring_step_v13(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base, cbuf[14], cbuf[15], v0=v0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15], axis=0)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, glb_k, glb_v, loc0_k, loc0_v, loc1_k, loc1_v, loc2_k, loc2_v, coda_k, coda_v, new_cbuf

        self.c_fused_r2 = mx.compile(fused_r2)
        self.c_fused_r3 = mx.compile(fused_r3)

    def _prefill_local_block(self, block: MorphLoopCanonVResBlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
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

    def _prefill_global_block(self, block: NoPEGlobalSSMaxSinkCanonBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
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
                state["coda_k"], state["coda_v"], state["cbuf"],
            ) = self.c_fused_r2(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["coda_k"], state["coda_v"], state["cbuf"],
            )
        else:
            (
                logits, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"], state["cbuf"],
            ) = self.c_fused_r3(
                tok_arr, pos_arr, state["pre_k"], state["pre_v"], state["glb_k"], state["glb_v"],
                state["loc_k"][0], state["loc_v"][0], state["loc_k"][1], state["loc_v"][1],
                state["loc_k"][2], state["loc_v"][2], state["coda_k"], state["coda_v"], state["cbuf"],
            )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 3) -> float:
        n_kv = self.cfg.n_kv_heads
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_toks = min(active_len, self.W)
        kv_bytes = ((2 + n_loops) * ring_toks + (active_len + 1)) * 2 * n_kv * d_head * 2
        canon_bytes = (4 + 4 * n_loops) * 3 * self.cfg.d_model * 2
        return round((kv_bytes + canon_bytes) / 1024.0, 2)

    def generate_fixed_tokens(
        self, tokenizer: Tokenizer, prompt: str, n_tokens: int = 256, rep_penalty: float = 1.12, n_loops: int = 3
    ) -> Dict[str, float]:
        prompt_ids = list(tokenizer.encode(prompt).ids) or [0]
        t0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["glb_k"], state["coda_k"], state["cbuf"])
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
        mx.eval(state["glb_k"], state["coda_k"], state["cbuf"])
        dec_sec = max(1e-6, time.perf_counter() - td0)
        return {
            "tok_per_sec": round(n_tokens / dec_sec, 1),
            "decode_bytes_per_sec": round(len(gen_bytes) / dec_sec, 1),
            "kv_fp16_kb": self.live_kv_fp16_kb(state["offset"], n_loops=n_loops),
            "prefill_ms": round(prefill_ms, 2),
        }
