"""
Milestone 44 — Fast 6-Layer Untied Dual-Memory Hybrid (brec/brec_dm6l.py):
Distills our Milestone 43 Dual-Memory breakthrough into a high-compute, fast-decode 6-layer blueprint:
  - 16B Full-Rank Compositional CharHead-8k (1-D AMP-safe char_alpha)
  - 6 UNIQUE (untied) layers at full d_model=384, n_heads=6, n_kv_heads=2, d_ffn=1024 (~9.17M params):
      L0 (SWA-128 RoPE + Canon-k4, emits V0) ->
      Prelude FG2-GDN+ (16 KB FP32 associative state, checkpointed during training) ->
      L1 (SWA-128 RoPE + Canon-k4 + V0) ->
      [Depth-2 Shared Global-NoPE KV Bank projected ONCE + 1 Learned Attention Sink] ->
      L2 (Global-NoPE SSMax-Sink + Canon-k4) ->
      L3 (SWA-128 RoPE + Canon-k4 + V0) ->
      L4 (Global-NoPE SSMax-Sink + Canon-k4) ->
      L5 (SWA-128 RoPE + Canon-k4 + V0) ->
      RMSNorm -> Tied LM Head + Soft-MTP (K=1)
  - Cuts sequential layer depth by 25% vs 8L -> targets ~105K+ B/s training, ~1.85 GB RAM,
    1,203 KB 8K KV cache, and ~1,150+ tok/s compiled BF16 8K decode.
"""
import math
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    FairGlobalNoPEBlock,
    FairHybridConfig,
    FairLocalSWABlock,
    _scatter_ring,
    _tail_buf3,
)
from brec.morphchar import LightweightMTPHead
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import DecoupledFG2DeltaBranchV14


def make_dm6l_9m_config(seq_len: int = 736) -> FairHybridConfig:
    """Fast 6-Layer Untied Dual-Memory Hybrid (~9.17M params, d=384, 6h/2kv, d_ffn=1024)."""
    return FairHybridConfig(
        name="brec-dm6l-9m",
        char_hidden=192,
        id_rank=192,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ffn=1024,
        swa_window=128,
        seq_len=seq_len,
    )


class BReCDM6LModel(nn.Module):
    """6-Layer Untied Dual-Memory Hybrid (Prelude FG2-GDN+ + Depth-2 Global-NoPE SSMax-Sink + 4x SWA-128)."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
    ):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)
        d_head = cfg.d_model // cfg.n_heads

        # 16B Full-Rank Compositional CharHead-8k (1-D AMP-safe char_alpha)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.ones((1,), dtype=mx.float32)

        # Dual-Memory Pillar 1: Prelude FG2-GDN+ (16 KB FP32 state)
        self.fg2_branch = DecoupledFG2DeltaBranchV14(
            cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size
        )

        # 4 Unique SWA-128 Local Blocks (L0, L1, L3, L5)
        self.local_0 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        self.local_1 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.local_3 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.local_5 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        # Dual-Memory Pillar 2: Depth-2 Shared Global-NoPE KV Bank + 1 Learned Attention Sink
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)
        self.sink_k = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)
        self.sink_v = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)

        # 2 Unique Global-NoPE Blocks (L2, L4)
        self.global_2 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.global_4 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)

        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]
        assert_no_zero_dim_params(self)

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
        def _inner(fg2_p, h_i):
            self.fg2_branch.update(fg2_p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

    def _ckpt_pair(self, g_block, l_block, h, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            l_block.update(lp)
            h_g = g_block(h_i, ka, va, gm, lpos)
            return l_block(h_g, swa_mask=sm, v0=v0_i)
        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(), l_block.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def forward_hidden(
        self, token_ids: mx.array, e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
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
        else:
            h = self.local_3(self.global_2(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)
            h = self.local_5(self.global_4(h, k_all, v_all, g_mask, log_pos), swa_mask=swa_mask, v0=v0)

        return self.core_norm(h), e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: bool = False) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(
        self, token_ids: mx.array, tok_byte_lens: mx.array, include_mtp: bool = True,
        n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(token_ids, use_checkpoint=use_checkpoint)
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

    def compute_loss_with_anytime(
        self, token_ids: mx.array, tok_byte_lens: mx.array, include_mtp: bool = True,
        n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None,
        anytime_w1: float = 0.0, anytime_w2: float = 0.0,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        return self.compute_loss(token_ids, tok_byte_lens, include_mtp=include_mtp, use_checkpoint=use_checkpoint)

    def ssmax_mean(self) -> float:
        vals = [
            mx.mean(nn.softplus(self.global_2.ssmax_s.astype(mx.float32))),
            mx.mean(nn.softplus(self.global_4.ssmax_s.astype(mx.float32))),
        ]
        m = mx.mean(mx.stack(vals))
        mx.eval(m)
        return float(m.item())

    def count_parameters(self) -> Dict[str, int]:
        return {"total": sum(v.size for _, v in tree_flatten(self.parameters()))}


class StaticBReCDM6LEngine:
    """Compiled sync-free Metal static-KV/ring/Canon/FG2 decode engine for BReCDM6LModel."""

    def __init__(self, model: BReCDM6LModel, global_cap: int = 4096):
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
        self._compile_kernel()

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

            logits = (m.core_norm(h) @ e_eff.T)[0, 0]
            new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
            new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s

        self.c_step = mx.compile(step_fn)

    def _prefill_local(self, block, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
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

    def _prefill_global(self, block, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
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
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        return round((kv_bytes + canon_bytes + fg2_bytes) / 1024.0, 2)
