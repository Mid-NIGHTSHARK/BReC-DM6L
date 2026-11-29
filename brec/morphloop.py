"""
BReC-v9 (MorphLoop-SWA-7M):
  1. Full-Rank Folded Compositional CharHead-8k (1.78M vs B0's 6.29M, 0 extra inference FLOPs).
  2. Strictly Causal Abacus Digit-Run Embeddings (0.01M): counts consecutive [0-9] digits with
     random per-sequence shift during training so digit column alignment generalizes OOD,
     while adding exact 0.0 to all non-digit prose & code tokens.
  3. KV-Pinned Weight-Tied Recurrent Core (MorphLoop) + 3:1 SWA-128 / 1-Global-KV Hybrid:
       - Prelude (SWA-128, O(1) ring KV) -> Single Pinned Global KV Bank (ONLY 1 global bank!)
       - 2-Block Recurrent Core (loop_local [SWA-128] + loop_global [attends to pinned Global KV])
         executed R=2 times with gated prelude input injection + per-loop step embeddings
       - Coda (SWA-128, O(1) ring KV)
     Total = 6.66M params (2.86x smaller than B0) at B0's full d=384 width, -18% fewer layer-token
     steps than B0, and ~0.19x live KV-cache at 4 KB context (>5x less chat memory!).
  4. Single-Pass Lossless Soft-MTP (K=1, 0.15M, tied to E_eff).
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

from brec.morphchar import LightweightMTPHead, PAD_BYTE, byte_level_token_to_bytes
from brec.morphchar_v4 import ReLU2MLP
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopConfig:
    name: str = "morphloop-swa-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK!
    id_rank: int = 192
    d_model: int = 384         # Matches B0's full representation width
    n_heads: int = 6
    n_kv_heads: int = 2        # d_head = 64
    d_ffn: int = 1024          # 2-matrix ReLU^2 MLP
    swa_window: int = 128      # Strictly causal sliding window (O(1) KV memory!)
    n_loops: int = 2           # R=2 recurrent passes => 1 + 2*2 + 1 = 6 effective layers
    max_digit_pos: int = 24    # Causal Abacus digit-run table size (1..24)
    train_digit_shift: int = 8 # Random shift in [0, 8] during training for OOD length generalization
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v3"


def make_swa_mask(seq_len: int, window: int, dtype=mx.float32) -> mx.array:
    """Strictly causal sliding-window additive mask [1, 1, L, L]: 0.0 if 0 <= i-j < W else -1e9."""
    idx = mx.arange(seq_len, dtype=mx.int32)
    diff = idx[:, None] - idx[None, :]
    allowed = (diff >= 0) & (diff < window)
    zero = mx.array(0.0, dtype=dtype)
    neg = mx.array(-1e9, dtype=dtype)
    return mx.where(allowed, zero, neg)[None, None, :, :]


class MorphLoopBlock(nn.Module):
    """QKNorm + Per-Head Attention Gate + ReLU^2 block supporting SWA-128 or Pinned Global KV."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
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
        self.ffn = ReLU2MLP(d_model, d_ffn)

        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale
            self.ffn.w_down.weight = self.ffn.w_down.weight * resid_scale

    def __call__(
        self,
        x: mx.array,
        pinned_kv: Optional[Tuple[mx.array, mx.array]] = None,
        swa_mask: Optional[mx.array] = None,
    ) -> mx.array:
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
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_kv_step(
        self,
        x: mx.array,
        offset: int,
        window: int,
        local_cache: Optional[Tuple[mx.array, mx.array]] = None,
        pinned_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        """Exact incremental KV-cached forward (O(1) W-1 ring cache for SWA, pinned bank for global)."""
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
        x = x + self.ffn(self.norm2(x))
        return x, new_local_cache


class MorphLoopModel(nn.Module):
    def __init__(self, cfg: MorphLoopConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Pure-digit lookup table: 1 iff token is a single ASCII digit '0'..'9', else 0
        is_dig = (
            (vocab_bytes_np[:, 0] >= 48)
            & (vocab_bytes_np[:, 0] <= 57)
            & (vocab_bytes_np[:, 1] == PAD_BYTE)
        ).astype(np.int32)
        self._is_digit_lut = mx.array(is_dig, dtype=mx.int32)

        # Stage 1: Full-Rank Factorized Compositional CharHead-8k (1.78M)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 1B: Strictly Causal Abacus Digit-Run Embeddings (row 0 strictly masked to 0.0)
        self.abacus_emb = nn.Embedding(cfg.max_digit_pos + 1, cfg.d_model)
        self.abacus_emb.weight = mx.random.normal((cfg.max_digit_pos + 1, cfg.d_model)) * 0.02

        # Stage 2A: Prelude (SWA-128)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Single Pinned Global KV Bank (ONLY 1 global KV bank for the entire model!)
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_rope = nn.RoPE(d_head, traditional=False, base=cfg.rope_theta)

        # Stage 2C: Weight-Tied Recurrent Core (2 blocks looped R times, with input injection + step emb)
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=True, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_emb = mx.zeros((cfg.n_loops, cfg.d_model))
        self.loop_inj_gate = mx.zeros((cfg.n_loops,))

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

    def compute_causal_digit_runs(self, token_ids: mx.array) -> mx.array:
        """Pure-MLX strictly causal consecutive-digit run length (0 for non-digits, 1..16 for digits)."""
        B, L = token_ids.shape
        is_d = self._is_digit_lut[token_ids]
        run = is_d
        cur = is_d
        zeros = mx.zeros((B, 1), dtype=mx.int32)
        for _ in range(15):
            prev = mx.concatenate([zeros, cur[:, :-1]], axis=1)
            cur = is_d * prev
            run = run + cur
        return run

    def _apply_abacus(self, x: mx.array, digit_runs: mx.array, digit_shift: Optional[mx.array] = None) -> mx.array:
        if digit_shift is not None:
            pos = mx.where(digit_runs > 0, mx.minimum(digit_runs + digit_shift, self.cfg.max_digit_pos), 0)
        else:
            pos = mx.minimum(digit_runs, self.cfg.max_digit_pos)
        ab = self.abacus_emb(pos).astype(x.dtype)
        return x + mx.where(digit_runs[:, :, None] > 0, ab, mx.array(0.0, dtype=x.dtype))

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

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        digit_shift: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        zero_abacus: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]
        if not zero_abacus:
            runs = self.compute_causal_digit_runs(token_ids)
            x = self._apply_abacus(x, runs, digit_shift=digit_shift)

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)
        global_kv = self._build_global_kv(h0, offset=0)

        h = h0
        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        for r in range(n_loops):
            r_idx = min(r, self.cfg.n_loops - 1)
            if r > 0:
                h = h + self.loop_inj_gate[r_idx].astype(h.dtype) * h0
            h = h + self.loop_emb[r_idx].astype(h.dtype)[None, None, :]
            h = self.loop_local(h, swa_mask=swa_mask)
            h = self.loop_global(h, pinned_kv=global_kv)

        h = self.coda(h, swa_mask=swa_mask)
        return self.core_norm(h), e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        digit_shift: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        zero_abacus: bool = False,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids,
            e_eff=e_eff,
            digit_shift=digit_shift,
            n_loops_override=n_loops_override,
            zero_char=zero_char,
            zero_eid=zero_eid,
            zero_abacus=zero_abacus,
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        digit_shift: Optional[mx.array] = None,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        zero_abacus: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(
            token_ids,
            digit_shift=digit_shift,
            n_loops_override=n_loops_override,
            zero_char=zero_char,
            zero_eid=zero_eid,
            zero_abacus=zero_abacus,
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
        abacus = self.abacus_emb.weight.size
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - char_head - abacus - mtp
        return {"total": total, "char_head": char_head, "abacus": abacus, "core": core, "mtp": mtp}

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


def step_morphloop_kv(
    model: MorphLoopModel,
    e_eff: mx.array,
    token_ids: mx.array,
    cache: Optional[Dict[str, Any]] = None,
    offset: int = 0,
) -> Tuple[mx.array, Dict[str, Any]]:
    """
    Exact incremental KV-cached forward for MorphLoopModel:
      - O(1) sliding-window ring buffers (W-1 tokens) for prelude, each loop_local, and coda.
      - ONLY 1 Global KV bank pinned across all recurrent loops.
    """
    B, T = token_ids.shape
    W = model.cfg.swa_window
    R = model.cfg.n_loops

    if cache is None:
        cache = {
            "prelude": None,
            "global": None,
            "loop_local": [None] * R,
            "coda": None,
            "digit_run": mx.zeros((B,), dtype=mx.int32),
        }

    # Exact incremental causal digit run
    if T == 1:
        is_d = model._is_digit_lut[token_ids]
        runs = mx.where(is_d > 0, mx.minimum(cache["digit_run"][:, None] + 1, 16), 0)
    else:
        runs = model.compute_causal_digit_runs(token_ids)
        if offset > 0:
            # Propagate carried digit run into leading digits of chunk
            prev_r = cache["digit_run"][:, None]
            pos_t = mx.arange(1, T + 1, dtype=mx.int32)[None, :]
            runs = mx.where(runs == pos_t, mx.minimum(runs + prev_r, 16), runs)
    new_digit_run = runs[:, -1]

    x = model._apply_abacus(e_eff[token_ids], runs, digit_shift=None)
    h0, new_pre = model.prelude.forward_kv_step(x, offset=offset, window=W, local_cache=cache["prelude"])

    # Update Single Pinned Global KV Bank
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
        h = h + model.loop_emb[r].astype(h.dtype)[None, None, :]
        h, lc = model.loop_local.forward_kv_step(h, offset=offset, window=W, local_cache=cache["loop_local"][r])
        new_loop_caches.append(lc)
        h, _ = model.loop_global.forward_kv_step(h, offset=offset, window=W, pinned_kv=new_global)

    h, new_coda = model.coda.forward_kv_step(h, offset=offset, window=W, local_cache=cache["coda"])
    new_cache = {
        "prelude": new_pre,
        "global": new_global,
        "loop_local": new_loop_caches,
        "coda": new_coda,
        "digit_run": new_digit_run,
    }
    return model.core_norm(h), new_cache


def measure_morphloop_kv_fp16_kb(cache: Dict[str, Any]) -> float:
    tensors = [cache["prelude"], cache["global"], cache["coda"], *cache["loop_local"]]
    total_b = 0
    for k, v in tensors:
        b = k.nbytes + v.nbytes
        total_b += (b // 2) if k.dtype == mx.float32 else b
    return round(total_b / 1024.0, 2)


def generate_morphloop_kv_cached(
    model: MorphLoopModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_bytes: int = 256,
    stop_char: str = "",
) -> Tuple[str, Dict[str, float]]:
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)
    prompt_ids = list(tokenizer.encode(prompt).ids)
    if not prompt_ids:
        prompt_ids = [0]

    t_pre0 = time.perf_counter()
    h, cache = step_morphloop_kv(model, e_eff, mx.array(prompt_ids, dtype=mx.int32)[None, :], cache=None, offset=0)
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
        h, cache = step_morphloop_kv(model, e_eff, mx.array([[nxt]], dtype=mx.int32), cache=cache, offset=offset)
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
        "kv_fp16_kb": measure_morphloop_kv_fp16_kb(cache),
    }
