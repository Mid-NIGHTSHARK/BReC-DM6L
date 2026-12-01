"""
Milestone 46 — Strictly Causal Random-Offset Abacus Digit-Position Embeddings on BReC-DM6L-9M:
Targets the project's 0.0% OOD 6-8 digit multi_digit_add wall (McLeish et al., NeurIPS 2024):
  - Automatically identifies bare digit tokens ('0'..'9') and leading-space digit tokens (' 0'..' 9')
    directly from vocab_bytes_np (zero tokenizer changes, works on all digits in math/code/prose).
  - Computes exact 0-indexed causal digit positions within every contiguous number in O(log L)
    vectorized Metal ops (12 steps for L <= 4096, ZERO Python loops, 0.00e+00 causality leak).
  - Training: adds a per-sequence random shift k ~ UniformInt(0, 12) so embedding indices [3..12]
    all receive balanced coverage across every digit slot even on 3-4 digit training numbers.
  - Inference: uses fixed eval_shift=4 so BOTH 3-4 digit ID (indices 4..7) and 6-8 digit OOD
    (indices 4..11) land strictly inside the maximally trained [3..12] interior, letting
    Depth-2 Global-NoPE align operands a[i] & b[i] directly regardless of digit length.
  - StaticBReCDM6LAbacusEngine: adds 1 single int32 scalar state (ab_run) for exact O(1) decode.
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import FairHybridConfig
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params


@dataclass
class BReCDM6LAbacusConfig(FairHybridConfig):
    name: str = "brec-dm6l-abacus-9m"
    abacus_max_pos: int = 32
    abacus_train_max_shift: int = 12  # k in [0, 12] -> indices 3..12 maximally balanced on 4-digit ID
    abacus_eval_shift: int = 4        # 8-digit OOD maps to indices 4..11 (100% inside [3..12])


def make_dm6l_abacus_9m_config(seq_len: int = 736) -> BReCDM6LAbacusConfig:
    return BReCDM6LAbacusConfig(
        name="brec-dm6l-abacus-9m",
        char_hidden=192,
        id_rank=192,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ffn=1024,
        swa_window=128,
        seq_len=seq_len,
        abacus_max_pos=32,
        abacus_train_max_shift=12,
        abacus_eval_shift=4,
    )


def build_digit_token_masks(vocab_bytes_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Derives exact boolean masks from vocab_bytes_np (shape [V, P], pad=256):
      - is_bare_dig[v] == True iff token v is a single ASCII digit '0'..'9' (48..57)
      - is_sp_dig[v]   == True iff token v is leading space (32) + single ASCII digit (48..57)
    """
    V, P = vocab_bytes_np.shape
    assert P >= 3, f"Expected max_token_bytes >= 3, got {P}"
    b0 = vocab_bytes_np[:, 0]
    b1 = vocab_bytes_np[:, 1]
    b2 = vocab_bytes_np[:, 2]
    is_bare = (b0 >= 48) & (b0 <= 57) & (b1 == 256)
    is_sp = (b0 == 32) & (b1 >= 48) & (b1 <= 57) & (b2 == 256)
    return is_bare.astype(np.bool_), is_sp.astype(np.bool_)


def _causal_cummax_last_axis(x: mx.array) -> mx.array:
    """Exact strictly-causal prefix maximum along axis=-1 in ceil(log2(L)) vectorized Metal ops."""
    L = x.shape[-1]
    out = x
    step = 1
    while step < L:
        pad = mx.full(out.shape[:-1] + (step,), -1, dtype=out.dtype)
        shifted = mx.concatenate([pad, out[..., :-step]], axis=-1)
        out = mx.maximum(out, shifted)
        step *= 2
    return out


class BReCDM6LAbacusModel(BReCDM6LModel):
    """BReC-DM6L-9M + Strictly Causal Random-Offset Abacus Digit-Position Embeddings."""

    def __init__(
        self,
        cfg: BReCDM6LAbacusConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
    ):
        super().__init__(cfg, vocab_bytes_np, fg2_heads=fg2_heads, fg2_d_head=fg2_d_head, fg2_chunk_size=fg2_chunk_size)
        is_bare_np, is_sp_np = build_digit_token_masks(vocab_bytes_np)
        # Underscore-prefixed so MLX treats them as frozen buffers, not trainable params
        self._is_bare_dig = mx.array(is_bare_np, dtype=mx.bool_)
        self._is_sp_dig = mx.array(is_sp_np, dtype=mx.bool_)

        # Zero-init so Step 0 matches v0.15.0 exactly and learns clean digit alignment via dL/dx
        self.abacus_emb = nn.Embedding(cfg.abacus_max_pos, cfg.d_model)
        self.abacus_emb.weight = mx.zeros((cfg.abacus_max_pos, cfg.d_model), dtype=mx.float32)
        assert_no_zero_dim_params(self)

    def compute_abacus_pos(self, token_ids: mx.array) -> mx.array:
        """
        Vectorized strictly causal 0-indexed digit position within each contiguous number (-1 for non-digits).
        token_ids: [B, L] int32 -> returns [B, L] int32.
        """
        B, L = token_ids.shape
        is_bare = self._is_bare_dig[token_ids]
        is_sp = self._is_sp_dig[token_ids]
        is_dig = is_bare | is_sp

        false_col = mx.zeros((B, 1), dtype=mx.bool_)
        prev_dig = mx.concatenate([false_col, is_dig[:, :-1]], axis=1) if L > 1 else false_col
        is_start = is_sp | (is_bare & (~prev_dig))

        t_idx = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :], (B, L))
        start_idx = mx.where(is_start, t_idx, mx.array(-1, dtype=mx.int32))
        last_start = _causal_cummax_last_axis(start_idx)
        return mx.where(is_dig, t_idx - last_start, mx.array(-1, dtype=mx.int32))

    def lookup_abacus(self, ab_pos: mx.array, dtype: mx.Dtype, abacus_shift: Optional[mx.array] = None) -> mx.array:
        """Maps causal digit positions (-1 or >=0) + shift to [B, L, D] embeddings (0 for non-digits)."""
        shift = mx.array(self.cfg.abacus_eval_shift, dtype=mx.int32) if abacus_shift is None else abacus_shift.astype(mx.int32)
        shifted = mx.clip(ab_pos + shift, 0, self.cfg.abacus_max_pos - 1)
        emb = self.abacus_emb(shifted).astype(dtype)
        mask = (ab_pos >= 0)[..., None]
        return mx.where(mask, emb, mx.zeros_like(emb))

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
        abacus_shift: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]
        ab_pos = self.compute_abacus_pos(token_ids)
        x = x + self.lookup_abacus(ab_pos, x.dtype, abacus_shift=abacus_shift)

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

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        use_checkpoint: bool = False,
        abacus_shift: Optional[mx.array] = None,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint, abacus_shift=abacus_shift
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
        abacus_shift: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        import math
        h, e_eff = self.forward_hidden(token_ids, use_checkpoint=use_checkpoint, abacus_shift=abacus_shift)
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


class StaticBReCDM6LAbacusEngine(StaticBReCDM6LEngine):
    """Compiled sync-free Metal decode engine for BReCDM6LAbacusModel (+1 int32 ab_run state)."""

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        w_idx = self._w_idx
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model
        eval_shift = int(self.cfg.abacus_eval_shift)
        max_pos = int(self.cfg.abacus_max_pos)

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

        def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, ab_run):
            x = e_eff[tok_id]
            tid_s = tok_id[0, 0]
            is_sp = m._is_sp_dig[tid_s]
            is_b = m._is_bare_dig[tid_s]
            new_ab = mx.where(is_sp, mx.array(0, dtype=mx.int32), mx.where(is_b, ab_run + 1, mx.array(-1, dtype=mx.int32)))
            ab_idx = mx.clip(new_ab + eval_shift, 0, max_pos - 1)
            ab_vec = mx.where(new_ab >= 0, m.abacus_emb.weight[ab_idx].astype(x.dtype), mx.zeros((D,), dtype=x.dtype))
            x = x + ab_vec[None, None, :]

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
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, new_ab

        self.c_step = mx.compile(step_fn)

    def prefill(self, token_ids: mx.array, n_loops: int = 1) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        ab_pos = m.compute_abacus_pos(token_ids)
        x = x + m.lookup_abacus(ab_pos, x.dtype, abacus_shift=None)
        ab_run = ab_pos[0, -1]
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
            "ab_run": ab_run,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        logits, state["rk_s"], state["rv_s"], state["glb_k"], state["glb_v"], state["cbuf"], state["fg2_s"], state["ab_run"] = self.c_step(
            tok_arr, pos_arr, state["rk_s"], state["rv_s"], state["glb_k"], state["glb_v"], state["cbuf"], state["fg2_s"], state["ab_run"]
        )
        state["offset"] = pos + 1
        return logits
