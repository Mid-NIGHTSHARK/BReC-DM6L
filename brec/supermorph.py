r"""
BReC-v7 (SuperMorphChar-12M):
  1. Digit-Atomic 2-Stage Superword Tokenizer (SuperMorph-8k):
       - Stage 1 (6,144 base tokens): Digit-atomic, Python-indent-preserving BPE.
       - Stage 2 (+2,048 cross-word superwords): Lifts whitespace walls via exact
         disjoint-batch vectorized BPE continuation, forming multi-word English & Python
         idioms ("of the ", "\n        return ", "self.assertEqual(") up to 16 bytes
         while keeping digits 0..9 100% isolated (0% digit merging, 100% Algo prefix alignment).
       - Serialized directly into a native Rust HuggingFace BPE tokenizer JSON (C-speed!).
  2. Compositional CharHead-8k (0.89M vs B0's 6.29M, max_token_bytes=16):
       - Solves SuperBPE's low-data vocabulary sparsity by sharing exact byte-level
         gradients across all 8,192 base tokens & superwords; folds to 0 inference FLOPs.
  3. Full-Fresh 8L GQA Core (11.02M, d=384, 6Q/2KV, ffn=896, 2:1 KV Sharing) + K=1 Soft-MTP (0.15M).
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import (
    MORPHCHAR_V2_PATTERN,
    MorphCharConfig,
    build_morphchar_tokenizer,
    byte_level_token_to_bytes,
)

# Stage-2 Rust regex: isolates every digit [0-9] and starts each line's \n-indent cleanly,
# allowing cross-word superword merges within a line while forbidding digit & cross-line merges.
SUPERMORPH_STAGE2_PATTERN = r"[0-9]|\n[^\n0-9]*"


def get_supermorph_config() -> MorphCharConfig:
    return MorphCharConfig(
        name="supermorph-12m",
        vocab_size=8192,
        max_token_bytes=16,
        d_char=16,
        char_hidden=96,
        id_rank=96,
        d_model=384,
        n_layers=8,
        n_heads=6,
        n_kv_heads=2,
        d_ffn=896,
        kv_share_every=2,  # 4 KV banks across 8 layers
        seq_len=576,       # Dynamically calibrated to ~2,048 B from exact train BPT
        rope_theta=10000.0,
        mtp_heads=1,
        mtp_weight=0.5,
        tokenizer_tag="supermorph_8k",
    )


def _read_balanced_sample(train_byte_path: str, total_mb: float = 8.0, n_slices: int = 8) -> bytes:
    """Read evenly spaced slices across train.bin for balanced Edu/Code/Algo superword discovery."""
    p = Path(train_byte_path)
    file_sz = p.stat().st_size
    want = int(total_mb * 1024 * 1024)
    if file_sz <= want:
        return p.read_bytes()
    slice_sz = want // n_slices
    stride = (file_sz - slice_sz) // max(1, n_slices - 1)
    chunks = []
    with open(p, "rb") as f:
        for i in range(n_slices):
            f.seek(i * stride)
            chunks.append(f.read(slice_sz))
    return b"\n".join(chunks)


def build_supermorph_tokenizer(
    train_byte_path: str,
    save_path: Path,
    stage1_vocab: int = 6144,
    total_vocab: int = 8192,
    stage1_sample_mb: float = 64.0,
    stage2_sample_mb: float = 8.0,
    max_super_bytes: int = 16,
    batch_k: int = 64,
    min_pair_count: int = 4,
) -> Tuple[Tokenizer, Dict[str, object]]:
    """
    Build a 2-stage Digit-Atomic Superword BPE tokenizer strictly from train.bin and save
    it as a native Rust HuggingFace BPE tokenizer JSON.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stage1_path = save_path.parent / f"_stage1_{stage1_vocab}.json"
    tok1 = build_morphchar_tokenizer(
        train_byte_path,
        stage1_path,
        vocab_size=stage1_vocab,
        sample_mb=stage1_sample_mb,
        pattern=MORPHCHAR_V2_PATTERN,
    )

    data = json.loads(stage1_path.read_text())
    vocab: Dict[str, int] = data["model"]["vocab"]
    merges: List = data["model"]["merges"]
    merges_are_lists = bool(merges) and isinstance(merges[0], list)

    # Encode balanced sample using Stage-1 tokenizer
    raw_s2 = _read_balanced_sample(train_byte_path, total_mb=stage2_sample_mb, n_slices=8)
    ids_parts = []
    step_b = 1024 * 1024
    for off in range(0, len(raw_s2), step_b):
        txt = raw_s2[off : off + step_b].decode("utf-8", errors="replace")
        ids_parts.append(np.asarray(tok1.encode(txt).ids, dtype=np.int32))
    ids = np.concatenate(ids_parts) if ids_parts else np.zeros((0,), dtype=np.int32)
    s1_tokens = int(len(ids))

    # Metadata tables indexed by token ID (dynamically grown up to total_vocab)
    id_to_str: List[str] = [""] * len(vocab)
    for ts, tid in vocab.items():
        id_to_str[tid] = ts

    is_digit = np.zeros(total_vocab, dtype=bool)
    starts_nl = np.zeros(total_vocab, dtype=bool)
    ends_nl = np.zeros(total_vocab, dtype=bool)
    tok_len = np.zeros(total_vocab, dtype=np.int32)

    for tid, ts in enumerate(id_to_str):
        rb = byte_level_token_to_bytes(ts)
        tok_len[tid] = len(rb)
        is_digit[tid] = any(48 <= b <= 57 for b in rb)
        starts_nl[tid] = (len(rb) > 0) and (rb[0] == 10)
        ends_nl[tid] = (len(rb) > 0) and (rb[-1] == 10)

    sample_superwords: List[str] = []
    stage2_added = 0

    while len(vocab) < total_vocab and len(ids) >= 2:
        a = ids[:-1]
        b = ids[1:]
        valid = (
            (~is_digit[a])
            & (~is_digit[b])
            & (~starts_nl[b])
            & (~ends_nl[a])
            & ((tok_len[a] + tok_len[b]) <= max_super_bytes)
            & (a != b)
        )
        va = a[valid]
        vb = b[valid]
        if len(va) == 0:
            break

        keys = (va.astype(np.int64) << 16) | vb.astype(np.int64)
        u_keys, u_cnts = np.unique(keys, return_counts=True)
        # Keep only pairs meeting min_pair_count and sort descending by frequency
        keep_freq = u_cnts >= min_pair_count
        if not np.any(keep_freq):
            break
        u_keys = u_keys[keep_freq]
        u_cnts = u_cnts[keep_freq]
        order = np.argsort(-u_cnts)

        used_ids = set()
        batch_left: List[int] = []
        batch_right: List[int] = []
        batch_new: List[int] = []
        need = min(batch_k, total_vocab - len(vocab))

        for idx in order:
            k = int(u_keys[idx])
            la = k >> 16
            rb_id = k & 0xFFFF
            if la in used_ids or rb_id in used_ids:
                continue
            new_str = id_to_str[la] + id_to_str[rb_id]
            if new_str in vocab:
                continue

            new_id = len(vocab)
            vocab[new_str] = new_id
            id_to_str.append(new_str)
            merges.append([id_to_str[la], id_to_str[rb_id]] if merges_are_lists else f"{id_to_str[la]} {id_to_str[rb_id]}")

            new_raw = byte_level_token_to_bytes(new_str)
            tok_len[new_id] = len(new_raw)
            is_digit[new_id] = any(48 <= x <= 57 for x in new_raw)
            starts_nl[new_id] = (len(new_raw) > 0) and (new_raw[0] == 10)
            ends_nl[new_id] = (len(new_raw) > 0) and (new_raw[-1] == 10)

            used_ids.add(la)
            used_ids.add(rb_id)
            batch_left.append(la)
            batch_right.append(rb_id)
            batch_new.append(new_id)
            stage2_added += 1
            if len(sample_superwords) < 30:
                sample_superwords.append(repr(new_raw.decode("utf-8", errors="replace")))
            if len(batch_left) >= need:
                break

        if not batch_left:
            break

        # Exact O(N) vectorized application of all disjoint merges in one pass
        left_map = np.full(len(vocab), -1, dtype=np.int32)
        for slot, la in enumerate(batch_left):
            left_map[la] = slot
        right_arr = np.asarray(batch_right, dtype=np.int32)
        new_arr = np.asarray(batch_new, dtype=np.int32)

        l_slot = left_map[ids[:-1]]
        hit = (l_slot >= 0) & (ids[1:] == right_arr[np.maximum(l_slot, 0)])
        hit_idx = np.flatnonzero(hit)
        if len(hit_idx) > 0:
            ids[hit_idx] = new_arr[l_slot[hit_idx]]
            keep_mask = np.ones(len(ids), dtype=bool)
            keep_mask[hit_idx + 1] = False
            ids = ids[keep_mask]

    # Switch pre-tokenizer Regex to Stage-2 pattern so Rust BPE applies Stage-1 then Stage-2 merges cleanly
    data["model"]["vocab"] = vocab
    data["model"]["merges"] = merges
    data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = SUPERMORPH_STAGE2_PATTERN
    save_path.write_text(json.dumps(data))
    if stage1_path.exists():
        stage1_path.unlink()

    tok_final = Tokenizer.from_file(str(save_path))
    info = {
        "stage1_vocab": stage1_vocab,
        "final_vocab": tok_final.get_vocab_size(),
        "stage2_superwords_added": stage2_added,
        "s2_sample_token_reduction_pct": round(100.0 * (1.0 - len(ids) / max(1, s1_tokens)), 2),
        "top_superwords": sample_superwords[:20],
    }
    return tok_final, info
