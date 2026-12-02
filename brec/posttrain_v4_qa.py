"""
Milestone 51 — Interactive Q&A + Long-Context Document Q&A SFT v4 (brec/posttrain_v4_qa.py):
Designed specifically for BReC-DM6L-50M-Instruct (interactive Hugging Face Gradio demo + 32 KB proof):
  - Clean unambiguous chat delimiter:
        ### User
        <instruction / document + question>

        ### Assistant
        <grounded response>
        ### End
  - Strict Disjoint Long-Context Document/Config/Code Q&A (trained <= 1.65 KB, zero overlap with
    passkey_v2, distractor_needle_v3, or the held-out eval_doc_qa_32k schema!) so the model
    generalizes zero-shot from <= 1.65 KB training to 16 KB and 32 KB interactive Document Q&A.
  - Real Python Coding Q&A (iamtarun/python_code_instructions_18k_alpaca) + Clean General Q&A
    (yahma/alpaca-cleaned) with deterministic built-in fallback if offline.
  - 40% pretraining replay to protect Code 2K/8K/16K, Edu 2K, and 99% zero-leak Algo ID.
"""
import random
from typing import Any, Dict, List, Tuple

from datasets import load_dataset
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from brec.posttrain_v3 import gen_kv_retrieval_example

STOP_MARKER = "### End"

# Training-only Document Q&A schema (STRICTLY disjoint from passkey_v2, distractor_needle_v3, AND eval_doc_qa_32k)
_TRAIN_DOC_KEYS = [
    "batch_stride", "cache_budget", "worker_port", "retry_limit", "shard_index",
    "queue_depth", "token_limit", "frame_rate", "node_weight", "sync_period",
    "flush_bytes", "stage_code", "probe_count", "clock_ticks", "merge_ratio",
]
_TRAIN_DOC_FILLER = [
    "Subsystem telemetry logs confirm normal steady-state memory throughput across active compute pipelines.",
    "Scheduled maintenance verified checksums on local storage partitions without interrupting background jobs.",
    "Pipeline metrics remain balanced across local workers and cache buffers during high-load benchmarks.",
    "Diagnostic traces indicate deterministic synchronization intervals across distributed execution nodes.",
    "Compiled kernel profiles show minimal allocation overhead during sequential streaming operations.",
]

# Held-out Evaluation Document Q&A schema (100% DISJOINT from training keys, filler, and phrasing)
_EVAL_DOC_KEYS = [
    "telemetry_beacon_id", "archive_vault_pin", "orbital_relay_code", "grid_substation_key",
]
_EVAL_DOC_FILLER = [
    "Coastal meteorological stations recorded steady barometric pressure along the western peninsula.",
    "Botanical surveys catalogued perennial grasses and mineral soils across upland watershed basins.",
    "Maritime navigation buoys transmitted routine acoustic bearings through the outer shipping channel.",
    "Archival librarians indexed regional cartography plates and nineteenth-century harbor ledgers.",
]

_BUILTIN_SYSTEMS_QA: List[Tuple[str, str]] = [
    (
        "What is BReC-DM6L?",
        "BReC-DM6L is a 6-layer Dual-Memory language model architecture that combines local sliding-window attention (SWA-128), two global NoPE attention layers with SSMax-Sink scaling, a fast associative memory prelude (FG2-GDN+), and a compositional byte-aware CharHead embedding.",
    ),
    (
        "Why does BReC-DM6L use much less KV cache than a standard Transformer?",
        "Because only 2 of its 6 layers maintain global KV caches while the other 4 layers use bounded 128-token sliding windows, cutting 8 KB KV memory by more than 6x compared to a dense global-attention Transformer.",
    ),
    (
        "How does BReC-DM6L extrapolate to 16 KB and 32 KB contexts when trained only on 2 KB?",
        "Its global attention layers avoid rotary position embeddings (NoPE) and instead use learned log-length SSMax scaling with a dedicated attention sink, preventing the positional phase collapse that breaks standard RoPE models beyond their training window.",
    ),
    (
        "Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters.",
        "```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = [c.lower() for c in s if c.isalnum()]\n    return cleaned == cleaned[::-1]\n```",
    ),
    (
        "Write a Python function `count_vowels(s)` that returns the number of vowels in a string.",
        "```python\ndef count_vowels(s: str) -> int:\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```",
    ),
    (
        "Write a Python function `binary_search(arr, target)` that returns the index of target or -1.",
        "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
    (
        "Write a Python function `flatten(nested)` that flattens one level of a list of lists.",
        "```python\ndef flatten(nested):\n    return [item for sub in nested for item in sub]\n```",
    ),
    (
        "Explain the difference between a list and a tuple in Python.",
        "A list is mutable, meaning its elements can be modified, appended, or removed after creation (`[1, 2, 3]`). A tuple is immutable (`(1, 2, 3)`), making it hashable when its contents are immutable and safer for fixed records or dictionary keys.",
    ),
    (
        "Why is memory bandwidth often the bottleneck during autoregressive LLM decoding?",
        "At batch size 1, each generated token performs only a small number of arithmetic operations per weight while still streaming the entire model weights and KV cache from memory, making decode speed bound by memory bandwidth rather than peak compute FLOPs.",
    ),
]


def format_qa_turn(user_msg: str, assistant_msg: str) -> str:
    return f"### User\n{user_msg.strip()}\n\n### Assistant\n{assistant_msg.strip()}\n{STOP_MARKER}\n"


def format_qa_prompt(user_msg: str) -> str:
    return f"### User\n{user_msg.strip()}\n\n### Assistant\n"


def gen_train_doc_qa_example(rng: random.Random, max_bytes: int = 1650) -> str:
    """Strictly <= 1.65 KB natural-language Document Q&A with a decoy and a mid-doc target fact."""
    target_k, decoy_k = rng.sample(_TRAIN_DOC_KEYS, 2)
    target_v = str(rng.randint(1000, 9999))
    decoy_v = str(rng.randint(1000, 9999))
    while decoy_v == target_v:
        decoy_v = str(rng.randint(1000, 9999))

    target_bytes = rng.randint(400, max(500, max_bytes - 220))
    lines = [f"[CONFIG] {decoy_k} = {decoy_v}"]
    cur_b = len(lines[0])
    while cur_b < target_bytes // 2:
        s = rng.choice(_TRAIN_DOC_FILLER)
        lines.append(s)
        cur_b += len(s) + 1
    lines.append(f"[CONFIG] {target_k} = {target_v}")
    cur_b += len(lines[-1]) + 1
    while cur_b < target_bytes:
        s = rng.choice(_TRAIN_DOC_FILLER)
        lines.append(s)
        cur_b += len(s) + 1

    doc = "\n".join(lines)
    q = f"Document:\n{doc}\n\nQuestion: What is the numeric value of {target_k}?"
    a = f"The numeric value of {target_k} is {target_v}."
    return format_qa_turn(q, a)


def _load_hf_qa_pools(max_py: int = 3500, max_gen: int = 2500) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    py_pool: List[Tuple[str, str]] = []
    gen_pool: List[Tuple[str, str]] = []

    try:
        ds_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        for row in ds_py:
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out or len(out) < 20:
                continue
            u = f"{inst}\n{inp}".strip() if inp else inst
            if 20 <= len(u) <= 450 and len(out) <= 850:
                py_pool.append((u, out))
                if len(py_pool) >= max_py:
                    break
    except Exception:
        pass

    try:
        ds_gen = load_dataset("yahma/alpaca-cleaned", split="train")
        for row in ds_gen:
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out or len(out) < 15:
                continue
            u = f"{inst}\n{inp}".strip() if inp else inst
            if 15 <= len(u) <= 380 and len(out) <= 650:
                gen_pool.append((u, out))
                if len(gen_pool) >= max_gen:
                    break
    except Exception:
        pass

    return py_pool, gen_pool


def build_sft_v4_qa_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_sft_windows: int = 12000,
    seed: int = 51001,
    use_hf_pools: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Packs SFT v4 interactive Q&A windows strictly <= 1.65 KB per long-doc example:
      - 22% Disjoint Natural-Language Document Q&A (<= 1.65 KB, teaches 1K->32K Doc Q&A)
      - 20% Disjoint Short KV Retrieval (<= 1.65 KB, teaches passkey/needle 1K->32K)
      - 33% Clean Python Coding Q&A (HF python_code_instructions + curated)
      - 25% General & Systems Q&A (HF alpaca-cleaned + curated)
    Combined with 40% pretraining replay inside MixedPosttrainLoader.
    """
    rng = random.Random(seed)
    py_pool, gen_pool = _load_hf_qa_pools() if use_hf_pools else ([], [])
    sep_ids = list(tokenizer.encode("\n\n").ids)
    packed: List[List[int]] = []
    cur: List[int] = []

    def _push(txt: str):
        nonlocal cur
        ids = list(tokenizer.encode(txt).ids)
        if len(ids) >= seq_len:
            ids = ids[: seq_len - 1]
        if len(cur) + len(ids) + len(sep_ids) > seq_len:
            if cur:
                pad_need = seq_len - len(cur)
                if pad_need > 0:
                    cur.extend(sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))
                packed.append(cur[:seq_len])
            cur = list(ids)
        else:
            if cur:
                cur.extend(sep_ids)
            cur.extend(ids)

    while len(packed) < n_sft_windows:
        u = rng.random()
        if u < 0.22:
            _push(gen_train_doc_qa_example(rng, max_bytes=1650))
        elif u < 0.42:
            _push(gen_kv_retrieval_example(rng, max_bytes=1650))
        elif u < 0.75:
            if py_pool and rng.random() < 0.92:
                q, a = rng.choice(py_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))
        else:
            if gen_pool and rng.random() < 0.85:
                q, a = rng.choice(gen_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))

    sft_arr = np.asarray(packed[:n_sft_windows], dtype=np.uint16)

    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_sft_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 51)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_arr = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_arr[i] = replay_tokens[off : off + seq_len]

    stats = {"py_pool_size": len(py_pool), "gen_pool_size": len(gen_pool), "sft_windows": len(sft_arr)}
    return sft_arr, rep_arr, stats


def generate_qa_static(
    engine,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    stop_str: str = STOP_MARKER,
) -> str:
    ids = tokenizer.encode(prompt).ids
    if not ids:
        return ""
    logits, st = engine.prefill(mx.array([ids], dtype=mx.int32))
    nxt = int(mx.argmax(logits[0, -1, :]).item())
    out_ids = [nxt]
    for _ in range(max_new_tokens - 1):
        txt = tokenizer.decode(out_ids)
        if stop_str and stop_str in txt:
            return txt.split(stop_str)[0].strip()
        logits_1 = engine.decode_one(nxt, st)
        nxt = int(mx.argmax(logits_1).item())
        out_ids.append(nxt)
    txt = tokenizer.decode(out_ids)
    return txt.split(stop_str)[0].strip() if (stop_str and stop_str in txt) else txt.strip()


def eval_doc_qa_long_context(
    engine,
    tokenizer: Tokenizer,
    contexts_bytes: Tuple[int, ...] = (1024, 4096, 8192, 16384, 32768),
    n_trials: int = 16,
    seed: int = 51999,
) -> Dict[str, Any]:
    """
    Zero-shot Natural-Language Document Q&A (1 KB -> 32 KB) using 100% unseen keys,
    unseen domain filler, a leading decoy, and a mid-document target fact.
    """
    rng = random.Random(seed)
    out: Dict[str, Any] = {}
    for ctx_b in contexts_bytes:
        tag = f"{ctx_b // 1024}K"
        exact = 0
        sample = ""
        for t in range(n_trials):
            tk, dk = rng.sample(_EVAL_DOC_KEYS, 2)
            tv = str(rng.randint(1000, 9999))
            dv = str(rng.randint(1000, 9999))
            while dv == tv:
                dv = str(rng.randint(1000, 9999))

            lines = [f"[RECORD] {dk} = {dv}"]
            cur = len(lines[0])
            half = max(200, (ctx_b - 260) // 2)
            while cur < half:
                s = rng.choice(_EVAL_DOC_FILLER)
                lines.append(s)
                cur += len(s) + 1
            lines.append(f"[RECORD] {tk} = {tv}")
            cur += len(lines[-1]) + 1
            while cur < max(half + 100, ctx_b - 220):
                s = rng.choice(_EVAL_DOC_FILLER)
                lines.append(s)
                cur += len(s) + 1

            prompt = format_qa_prompt(f"Document:\n" + "\n".join(lines) + f"\n\nQuestion: What is the numeric value of {tk}?")
            ans = generate_qa_static(engine, tokenizer, prompt, max_new_tokens=32, stop_str=STOP_MARKER)
            if t == 0:
                sample = f"Q({tk}, truth={tv}) -> {ans}"
            if tv in ans and dv not in ans:
                exact += 1
        out[tag] = {
            "em_pct": round(100.0 * exact / n_trials, 1),
            "correct": exact,
            "n_trials": n_trials,
            "sample": sample,
        }
    return out
