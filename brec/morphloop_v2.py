"""
BReC-v9.1 (MorphLoop-v2-7M):
  - Clean Digit-Atomic mc8k_v3 + Full-Rank Folded Compositional CharHead-8k (1.78M, zero Abacus shift noise).
  - R=3 Weight-Tied Recurrent Core (4 unique blocks -> 8 effective layers at full d=384 width = 6.66M params!).
  - Per-loop step embeddings, prelude input injection gates, and learned per-loop residual scales.
  - 3:1 Sliding-Window Attention (W=128, O(1) ring KV) + ONLY 1 Pinned Global KV Bank (~0.23x KV @ 4 KB).
  - Single-Pass Lossless Soft-MTP (K=1, 0.15M, tied to E_eff).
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
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopV2Config:
    name: str = "morphloop-v2-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK!
    id_rank: int = 192
    d_model: int = 384         # Matches B0's full representation width
    n_heads: int = 6
    n_kv_heads: int = 2        # d_head = 64
    d_ffn: int = 1024          # 2-matrix ReLU^2 MLP
    swa_window: int = 128      # Strictly causal sliding window (O(1) ring KV!)
    n_loops: int = 3           # R=3 => 1 + 3*2 + 1 = 8 effective layers (matches B0 depth at 6.66M!)
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v3"


class MorphLoopV2Model(nn.Module):
    def __init__(self, cfg: MorphLoopV2Config, vocab_bytes_np: np.ndarray):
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

        # Stage 2A: Prelude (SWA-128)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Single Pinned Global KV Bank
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_rope = nn.RoPE(d_head, traditional=False, base=cfg.rope_theta)

        # Stage 2C: Weight-Tied Recurrent Core (2 blocks looped R=3 times => 8 effective layers)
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
        self.loop_step_scale = mx.ones((cfg.n_loops,))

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
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)
        global_kv = self._build_global_kv(h0, offset=0)

        h = h0
        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        for r in range(n_loops):
            r_idx = min(r, self.cfg.n_loops - 1)
            if r > 0:
                h = h + self.loop_inj_gate[r_idx].astype(h.dtype) * h0
            h_in = h + self.loop_emb[r_idx].astype(h.dtype)[None, None, :]
            h_mid = self.loop_local(h_in, swa_mask=swa_mask)
            h_out = self.loop_global(h_mid, pinned_kv=global_kv)
            h = h_in + self.loop_step_scale[r_idx].astype(h.dtype) * (h_out - h_in)

        h = self.coda(h, swa_mask=swa_mask)
        return self.core_norm(h), e_eff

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
        h, e_eff = self.forward_hidden(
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
        return {"total": total, "char_head": char_head, "core": core, "mtp": mtp}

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


def step_morphloop_v2_kv(
    model: MorphLoopV2Model,
    e_eff: mx.array,
    token_ids: mx.array,
    cache: Optional[Dict[str, Any]] = None,
    offset: int = 0,
) -> Tuple[mx.array, Dict[str, Any]]:
    W = model.cfg.swa_window
    R = model.cfg.n_loops
    if cache is None:
        cache = {"prelude": None, "global": None, "loop_local": [None] * R, "coda": None}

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
        h_mid, lc = model.loop_local.forward_kv_step(h_in, offset=offset, window=W, local_cache=cache["loop_local"][r])
        new_loop_caches.append(lc)
        h_out, _ = model.loop_global.forward_kv_step(h_mid, offset=offset, window=W, pinned_kv=new_global)
        h = h_in + model.loop_step_scale[r].astype(h.dtype) * (h_out - h_in)

    h, new_coda = model.coda.forward_kv_step(h, offset=offset, window=W, local_cache=cache["coda"])
    return model.core_norm(h), {
        "prelude": new_pre,
        "global": new_global,
        "loop_local": new_loop_caches,
        "coda": new_coda,
    }


def measure_v2_kv_fp16_kb(cache: Dict[str, Any]) -> float:
    tensors = [cache["prelude"], cache["global"], cache["coda"], *cache["loop_local"]]
    total_b = 0
    for k, v in tensors:
        b = k.nbytes + v.nbytes
        total_b += (b // 2) if k.dtype == mx.float32 else b
    return round(total_b / 1024.0, 2)


def generate_morphloop_v2_kv_cached(
    model: MorphLoopV2Model,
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
    h, cache = step_morphloop_v2_kv(model, e_eff, mx.array(prompt_ids, dtype=mx.int32)[None, :], cache=None, offset=0)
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
        h, cache = step_morphloop_v2_kv(model, e_eff, mx.array([[nxt]], dtype=mx.int32), cache=cache, offset=offset)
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
        "kv_fp16_kb": measure_v2_kv_fp16_kb(cache),
    }
