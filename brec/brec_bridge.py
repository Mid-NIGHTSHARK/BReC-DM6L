"""
Milestone 64 — BReC-Bridge: Architecture-Preserving Cross-Tokenizer Knowledge Transfer
Transfers dark knowledge & representation geometry from a frozen 4B Transformer (e.g. Qwen3-4B,
151k BPE) directly into 100% pure BReC-DM6L-v2 (16k MorphChar, 6 layers) with ZERO copied weights,
ZERO tokenizer changes, and ZERO extra inference parameters.

Two core mechanisms at exact UTF-8 byte-boundary synchronization points:
  1. PrefixBridge-KL: Exact static prefix marginalization pi: V_teacher -> V_student mapping
     Qwen3's top-K candidate probabilities into MorphChar-16k's native vocabulary.
  2. Span-RepKD: Direct cosine alignment (via Ridge-initialized, discarded-after-training linear
     projector) + rotation-free within-sequence Relational Gram matrix alignment.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer


def _build_gpt2_u2b() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _build_gpt2_u2b()


def _id_to_raw_bytes(tok, tid: int) -> bytes:
    """Exact raw UTF-8 byte sequence for any GPT-2 byte-level BPE token (zero U+FFFD loss)."""
    ts = tok.id_to_token(tid) if hasattr(tok, "id_to_token") else tok.convert_ids_to_tokens(tid)
    if not ts:
        return b""
    if ts.startswith("<|") and ts.endswith("|>"):
        return b""
    return bytes(_U2B[ch] for ch in ts if ch in _U2B)


def build_exact_prefix_map(q_tok, s_tok: Tokenizer, q_vocab_size: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Builds exact deterministic map pi: V_teacher -> V_student verified at the RAW UTF-8 BYTE level:
      raw_bytes(q_tok[tid]).startswith(raw_bytes(s_tok[pi[tid]]))
    Handles ASCII, Python, and multi-byte UTF-8 cleanly without U+FFFD distortion.
    """
    s_vocab = s_tok.get_vocab_size()
    s_raw = [_id_to_raw_bytes(s_tok, i) for i in range(s_vocab)]
    single_byte_to_sid = {b[0]: i for i, b in enumerate(s_raw) if len(b) == 1}

    pi = np.full(q_vocab_size, -1, dtype=np.int32)
    mapped = 0
    for tid in range(q_vocab_size):
        t_bytes = _id_to_raw_bytes(q_tok, tid)
        if not t_bytes:
            continue
        # Try fast MorphChar encode if valid UTF-8, else exact leading-byte fallback
        s0 = -1
        try:
            t_str = t_bytes.decode("utf-8")
            s_ids = s_tok.encode(t_str).ids
            if s_ids:
                cand = int(s_ids[0])
                if s_raw[cand] and t_bytes.startswith(s_raw[cand]):
                    s0 = cand
        except UnicodeDecodeError:
            pass
        if s0 < 0:
            s0 = single_byte_to_sid.get(t_bytes[0], -1)
        if s0 >= 0:
            pi[tid] = s0
            mapped += 1
    stats = {
        "q_vocab_size": int(q_vocab_size),
        "mapped_tokens": int(mapped),
        "mapped_pct": round(100.0 * mapped / max(1, q_vocab_size), 2),
    }
    return pi, stats


def build_token_byte_lens(tok, vocab_size: int, is_hf_fast: bool = False) -> np.ndarray:
    """Precomputes exact raw UTF-8 byte length of every token ID for lossless byte-offset alignment."""
    lens = np.zeros(vocab_size, dtype=np.int32)
    for tid in range(vocab_size):
        lens[tid] = len(_id_to_raw_bytes(tok, tid))
    return lens


def align_text_window(
    text: str,
    q_tok,
    s_tok: Tokenizer,
    s_tok_blens: np.ndarray,
    t_tok_blens: np.ndarray,
    seq_len: int = 704,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Encodes `text` with both student (MorphChar-16k) and teacher (Qwen3), trims cleanly to `seq_len`
    student tokens, and returns:
      - s_ids: (seq_len,) uint16
      - t_ids: (L_t,) int32
      - sync_s: (M,) int32 student positions i in [0, seq_len - 2]
      - sync_t: (M,) int32 teacher positions j in [0, L_t - 2]
    such that the UTF-8 byte prefix ending at student token i equals the UTF-8 byte prefix ending at
    teacher token j identically (so logits_S[i] and logits_T[j] predict the exact same next bytes).
    """
    s_list = s_tok.encode(text).ids
    if len(s_list) < seq_len:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    s_ids = np.asarray(s_list[:seq_len], dtype=np.uint16)
    # Re-decode the exact `seq_len` student slice so teacher sees the identical byte string
    exact_text = s_tok.decode(s_ids.tolist())
    t_list = q_tok.encode(exact_text, add_special_tokens=False)
    if len(t_list) < 8:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    t_ids = np.asarray(t_list, dtype=np.int32)

    s_ends = np.cumsum(s_tok_blens[s_ids], dtype=np.int64)
    t_ends = np.cumsum(t_tok_blens[np.clip(t_ids, 0, len(t_tok_blens) - 1)], dtype=np.int64)
    if s_ends[-1] != t_ends[-1]:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )

    # Intersect all boundary offsets strictly before the final token (so i+1 and j+1 exist)
    s_valid = s_ends[:-1]
    t_valid = t_ends[:-1]
    _, idx_s, idx_t = np.intersect1d(s_valid, t_valid, return_indices=True)
    return s_ids, t_ids, idx_s.astype(np.int32), idx_t.astype(np.int32)


def aggregate_teacher_topk_to_student(
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    pi_map: np.ndarray,
    tau: float = 1.5,
    k_student: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregates teacher top-K logits at M synchronized positions into student vocabulary space
    via exact prefix marginalization:
      q_T(v) = sum_{k : pi(w_k) == v} softmax(top_vals / tau)_k  (renormalized over valid mapped mass).
    Returns:
      - st_ids:   (M, k_student) uint16
      - st_probs: (M, k_student) float16
      - st_ent:   (M,) float16  (-sum q_T * log q_T, for exact non-negative KL logging)
    """
    M, _ = top_ids.shape
    scaled = (top_vals.astype(np.float32) / float(tau))
    scaled -= scaled.max(axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)

    mapped = pi_map[np.clip(top_ids, 0, len(pi_map) - 1)]
    st_ids = np.zeros((M, k_student), dtype=np.uint16)
    st_probs = np.zeros((M, k_student), dtype=np.float32)
    st_ent = np.zeros((M,), dtype=np.float32)

    for m in range(M):
        acc: Dict[int, float] = {}
        row_m = mapped[m]
        row_p = probs[m]
        for k in range(len(row_m)):
            sid = int(row_m[k])
            if sid < 0:
                continue
            acc[sid] = acc.get(sid, 0.0) + float(row_p[k])
        if not acc:
            continue
        items = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:k_student]
        tot = sum(p for _, p in items)
        if tot <= 1e-9:
            continue
        ent = 0.0
        for j, (sid, p) in enumerate(items):
            pn = p / tot
            st_ids[m, j] = sid
            st_probs[m, j] = pn
            if pn > 1e-9:
                ent -= pn * float(np.log(pn))
        st_ent[m] = ent

    return st_ids, st_probs.astype(np.float16), st_ent.astype(np.float16)


class RepKDProjector(nn.Module):
    """Training-only linear projector (d_student -> d_teacher), strictly discarded before saving BReC."""

    def __init__(self, d_student: int = 768, d_teacher: int = 2560):
        super().__init__()
        self.proj = nn.Linear(d_student, d_teacher, bias=False)

    def __call__(self, h_s: mx.array) -> mx.array:
        return self.proj(h_s)


def fit_ridge_projector_init(
    h_s_np: np.ndarray,
    h_t_np: np.ndarray,
    ridge_lambda: float = 1e-2,
) -> np.ndarray:
    """
    Closed-form Ridge regression W = (H_s^T H_s + lam*I)^{-1} H_s^T H_t -> returns (d_teacher, d_student)
    for nn.Linear.weight so Span-RepKD starts aligned at step 0 with zero random-projector shock.
    """
    hs = h_s_np.astype(np.float64)
    ht = h_t_np.astype(np.float64)
    # Unit-normalize teacher targets to match cosine loss geometry
    ht = ht / np.maximum(np.linalg.norm(ht, axis=-1, keepdims=True), 1e-6)
    d_s = hs.shape[1]
    gram = hs.T @ hs + ridge_lambda * np.eye(d_s, dtype=np.float64)
    rhs = hs.T @ ht
    w = np.linalg.solve(gram, rhs)  # (d_s, d_t)
    return w.T.astype(np.float32)


def compute_prefix_bridge_kl(
    ntp_logits: mx.array,
    kd_ids: mx.array,
    kd_probs: mx.array,
    kd_ent: mx.array,
    sync_mask: mx.array,
    tau: float = 1.5,
) -> Tuple[mx.array, mx.array]:
    """
    Computes exact PrefixBridge forward KL on synchronized byte boundaries:
      KL(q_T || p_S(tau)) = -H(q_T) - sum_{k=1}^{16} q_T(v_k) * log_softmax(logits / tau)[v_k]
    Returns (kl_mean_per_sync_tok, valid_sync_count).
    """
    logits_f = ntp_logits.astype(mx.float32) / float(tau)
    lse = mx.logsumexp(logits_f, axis=-1, keepdims=True)
    log_p = logits_f - lse  # (B, L-1, V)
    gathered_lp = mx.take_along_axis(log_p, kd_ids.astype(mx.int32), axis=-1)  # (B, L-1, K)
    ce_soft = -mx.sum(kd_probs.astype(mx.float32) * gathered_lp, axis=-1)  # (B, L-1)
    kl_tok = mx.maximum(ce_soft - kd_ent.astype(mx.float32), 0.0)
    m = sync_mask.astype(mx.float32)
    denom = mx.maximum(mx.sum(m), 1.0)
    return mx.sum(kl_tok * m) / denom, mx.sum(m)


def compute_span_rep_kd(
    h_student: mx.array,
    rep_s_idx: mx.array,
    rep_h_t_norm: mx.array,
    rep_valid: mx.array,
    projector: RepKDProjector,
) -> Tuple[mx.array, mx.array, mx.array]:
    """
    Computes Span-RepKD at K synchronized span boundaries per sequence:
      - Direct Cosine Alignment: 1 - cos(P(h_S), h_T)
      - Rotation-Free Relational Gram Alignment: MSE(G_S, G_T) on native 768-dim vs 2560-dim unit vectors
    Returns (total_rep_loss, cos_loss, gram_loss).
    """
    B, K = rep_s_idx.shape
    b_idx = mx.arange(B, dtype=mx.int32)[:, None]
    hs = h_student[b_idx, rep_s_idx.astype(mx.int32), :]  # (B, K, D_s)
    hs_f = hs.astype(mx.float32)
    ht_u = rep_h_t_norm.astype(mx.float32)  # already unit-normalized (B, K, D_t)

    # 1. Direct cosine alignment via training-only projector
    zs = projector(hs_f).astype(mx.float32)
    zs_u = zs / mx.maximum(mx.sqrt(mx.sum(zs * zs, axis=-1, keepdims=True)), 1e-6)
    cos_tok = 1.0 - mx.sum(zs_u * ht_u, axis=-1)  # (B, K)
    v_f = rep_valid.astype(mx.float32)  # (B, K)
    cos_loss = mx.sum(cos_tok * v_f) / mx.maximum(mx.sum(v_f), 1.0)

    # 2. Rotation-invariant within-sequence Relational Gram matrix alignment (directly on native h_S)
    hs_u = hs_f / mx.maximum(mx.sqrt(mx.sum(hs_f * hs_f, axis=-1, keepdims=True)), 1e-6)
    g_s = mx.matmul(hs_u, mx.swapaxes(hs_u, -1, -2))  # (B, K, K)
    g_t = mx.matmul(ht_u, mx.swapaxes(ht_u, -1, -2))  # (B, K, K)
    pair_mask = v_f[:, :, None] * v_f[:, None, :]
    gram_loss = mx.sum(((g_s - g_t) ** 2) * pair_mask) / mx.maximum(mx.sum(pair_mask), 1.0)

    return 0.5 * cos_loss + 2.0 * gram_loss, cos_loss, gram_loss

def compute_cond_prefix_bridge_kl(
    ntp_logits: mx.array,
    kd_ids: mx.array,
    kd_probs: mx.array,
    kd_ent: mx.array,
    sync_mask: mx.array,
    tau: float = 1.5,
) -> Tuple[mx.array, mx.array]:
    """
    Support-Restricted Conditional PrefixBridge-KL (Bayes-exact, ZERO tail-crushing):
    Computes student log_softmax strictly over the teacher's valid candidate support S_K
    so out-of-support vocabulary tokens receive identically ZERO KL gradient while full CE
    maintains global calibration.
    """
    valid_k = kd_probs > 1e-7
    g_logits = mx.take_along_axis(ntp_logits.astype(mx.float32) / float(tau), kd_ids.astype(mx.int32), axis=-1)
    g_masked = mx.where(valid_k, g_logits, mx.array(-1e9, dtype=mx.float32))
    log_p_cond = g_masked - mx.logsumexp(g_masked, axis=-1, keepdims=True)
    ce_cond = -mx.sum(mx.where(valid_k, kd_probs.astype(mx.float32) * log_p_cond, mx.array(0.0, dtype=mx.float32)), axis=-1)
    kl_tok = mx.maximum(ce_cond - kd_ent.astype(mx.float32), 0.0)
    m = sync_mask.astype(mx.float32)
    denom = mx.maximum(mx.sum(m), 1.0)
    return mx.sum(kl_tok * m) / denom, mx.sum(m)
