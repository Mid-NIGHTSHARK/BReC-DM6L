import math
from typing import Dict, Tuple, Union
import mlx.core as mx
import mlx.nn as nn


def compute_whitespace_prior(byte_ids: mx.array) -> mx.array:
    """
    Strictly causal WORD-END boundary prior for annealed warm-start.
    Fires on the first whitespace byte right AFTER a word finishes (is_ws & ~prev_ws)
    and on structural punctuation/code delimiters (\n, (), {}, [], ;, :, ,, .).
    """
    B, L = byte_ids.shape
    prev = mx.concatenate([mx.zeros((B, 1), dtype=byte_ids.dtype), byte_ids[:, :-1]], axis=1)

    is_ws = (byte_ids == 9) | (byte_ids == 10) | (byte_ids == 13) | (byte_ids == 32)
    prev_ws = (prev == 9) | (prev == 10) | (prev == 13) | (prev == 32)

    word_end = is_ws & (~prev_ws)
    is_delim = (
        (byte_ids == 10)
        | (byte_ids == 40)
        | (byte_ids == 41)
        | (byte_ids == 44)
        | (byte_ids == 46)
        | (byte_ids == 58)
        | (byte_ids == 59)
        | (byte_ids == 91)
        | (byte_ids == 93)
        | (byte_ids == 123)
        | (byte_ids == 125)
    )
    boundary = word_end | is_delim
    first = mx.ones((B, 1), dtype=mx.bool_)
    boundary = mx.concatenate([first, boundary[:, 1:]], axis=1)
    return mx.stop_gradient(boundary.astype(mx.float32))


def parallel_ema_scan(u: mx.array, a: mx.array) -> mx.array:
    """Exact parallel prefix scan for 1st-order EMA recurrence in float32."""
    orig_dtype = u.dtype
    u = u.astype(mx.float32)
    a = a.astype(mx.float32)
    M = u.shape[1]
    step = 1
    while step < M:
        u_right = a[:, step:, :] * u[:, :-step, :] + u[:, step:, :]
        a_right = a[:, step:, :] * a[:, :-step, :]
        u = mx.concatenate([u[:, :step, :], u_right], axis=1)
        a = mx.concatenate([a[:, :step, :], a_right], axis=1)
        step *= 2
    return u.astype(orig_dtype)


class DynamicChunker(nn.Module):
    """1-stage H-Net causal cosine boundary router + fixed-capacity bucket packer."""

    def __init__(self, d_byte: int, target_chunk_size: float = 4.5, max_chunks: int = 512):
        super().__init__()
        self.d_byte = d_byte
        self.target_chunk_size = target_chunk_size
        self.max_chunks = max_chunks

        self.w_q = nn.Linear(d_byte, d_byte, bias=False)
        self.w_k = nn.Linear(d_byte, d_byte, bias=False)
        self.logit_scale = mx.array(4.0)
        self.logit_threshold = mx.array(1.0 + 0.85 / math.sqrt(d_byte))

    def __call__(self, z: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        B, L, D = z.shape
        M = min(self.max_chunks, L)

        q = self.w_q(z[:, 1:, :])
        k = self.w_k(z[:, :-1, :])

        q_f = q.astype(mx.float32)
        k_f = k.astype(mx.float32)
        q_norm = mx.sqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6)
        k_norm = mx.sqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)
        cos_sim = mx.sum((q_f / q_norm) * (k_f / k_norm), axis=-1)
        dissim = 1.0 - cos_sim

        logits_rest = self.logit_scale * (dissim - self.logit_threshold)
        logits_0 = mx.full((B, 1), 10.0, dtype=mx.float32)
        logits_all = mx.concatenate([logits_0, logits_rest], axis=1)

        p_rest = mx.sigmoid(logits_rest)
        p_0 = mx.ones((B, 1), dtype=mx.float32)
        p_all = mx.concatenate([p_0, p_rest], axis=1)

        b_rest = mx.stop_gradient((p_rest >= 0.5).astype(mx.float32))
        b_all = mx.stop_gradient(mx.concatenate([p_0, b_rest], axis=1))

        pos = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :], (B, L))
        sort_key = mx.where(b_all > 0.5, pos, L + pos)
        sorted_idx = mx.stop_gradient(mx.argsort(sort_key, axis=1)[:, :M])

        num_chunks = mx.stop_gradient(mx.sum(b_all.astype(mx.int32), axis=1))
        chunk_mask = mx.stop_gradient(mx.arange(M, dtype=mx.int32)[None, :] < num_chunks[:, None])

        chunks = mx.take_along_axis(z, sorted_idx[:, :, None], axis=1)
        chunks = mx.where(chunk_mask[:, :, None], chunks, mx.array(0.0, dtype=z.dtype))

        p_sel = mx.take_along_axis(p_all, sorted_idx, axis=1)
        p_sel = mx.where(chunk_mask, p_sel, mx.array(1.0, dtype=mx.float32))

        chunk_ids = mx.cumsum(b_all.astype(mx.int32), axis=1) - 1
        chunk_ids = mx.stop_gradient(mx.minimum(chunk_ids, M - 1))

        overflow_frac = mx.mean((num_chunks > M).astype(mx.float32))
        mean_chunk_size = mx.array(float(L), dtype=mx.float32) / mx.maximum(
            mx.mean(num_chunks.astype(mx.float32)), mx.array(1.0, dtype=mx.float32)
        )

        aux = {
            "chunk_mask": chunk_mask,
            "p_sel": p_sel,
            "chunk_ids": chunk_ids,
            "p_all": p_all,
            "logits_all": logits_all,
            "b_all": b_all,
            "overflow_frac": overflow_frac,
            "mean_chunk_size": mean_chunk_size,
        }
        return chunks, aux


class SmoothDechunker(nn.Module):
    """H-Net causal EMA smoother + pre-gate RMSNorm + STE confidence gate + balanced residual merge."""

    def __init__(self, d_byte: int, skip_weight: float = 0.5):
        super().__init__()
        self.skip_weight = float(skip_weight)
        self.skip_norm = nn.RMSNorm(d_byte)
        self.core_norm = nn.RMSNorm(d_byte)
        self.out_proj = nn.Linear(d_byte, d_byte, bias=False)

    def __call__(
        self,
        y_chunk: mx.array,
        z_enc: mx.array,
        aux: Dict[str, mx.array],
        return_parts: bool = False,
    ) -> Union[mx.array, Tuple[mx.array, mx.array]]:
        p_sel = aux["p_sel"][:, :, None]
        a = 1.0 - p_sel
        u = p_sel * y_chunk.astype(mx.float32)
        y_smooth = parallel_ema_scan(u, a).astype(y_chunk.dtype)

        chunk_ids = mx.stop_gradient(aux["chunk_ids"])
        y_exp = mx.take_along_axis(y_smooth, chunk_ids[:, :, None], axis=1)

        y_exp_norm = self.core_norm(y_exp)

        p_all = aux["p_all"]
        b_all = mx.stop_gradient(aux["b_all"])
        p_conf = mx.where(b_all > 0.5, p_all, 1.0 - p_all)
        c_ste = (p_conf + mx.stop_gradient(1.0 - p_conf)).astype(y_exp_norm.dtype)
        y_gated = y_exp_norm * c_ste[:, :, None]

        y_core = self.out_proj(y_gated)
        h = mx.array(self.skip_weight, dtype=z_enc.dtype) * self.skip_norm(z_enc) + y_core
        if return_parts:
            return h, y_core
        return h
