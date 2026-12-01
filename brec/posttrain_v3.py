"""
Milestone 48 — Offline Post-Training / WSD-Anneal SFT v3 Data & Zero-Leak Evaluators (brec/posttrain_v3.py):
Tests two true generalization ceilings on our saved 18M checkpoints (BReC-DM6L-18M vs B0-Standard-18M)
strictly trained at <= 2 KB context (seq_len=736) with 45% pretraining replay:
  1. Zero-Shot 4x Long-Context Retrieval (1K / 4K / 8K):
       - Trains ONLY on <= 1.8 KB Python variable lookups using completely disjoint variable names
         and disjoint filler functions (NEVER secret_alpha, secret_beta, or process_record), with
         distractor variables before & after the target key.
       - Evaluates zero-shot on passkey_v2 (1K/4K/8K) PLUS eval_distractor_needle_v3 (target buried
         at 40% depth behind a leading distractor key at 1K/4K/8K).
  2. True OOD Length-Generalizing CoT Reasoning (6-9 hops / 6-8 digits):
       - Trains strictly on 3-4 hop MOD_COT / TRACE_COT and 2-4 digit RADD (LSB-first carry) / ADD_COT.
       - Evaluates zero-shot on OOD 6-9 hop MOD_COT / TRACE_COT and OOD 6-8 digit RADD / ADD_COT
         using compiled static engines for fast exact-match verification.
"""
import math
import random
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import byte_level_token_to_bytes


# Strictly disjoint from passkey_v2 ("secret_alpha", "secret_beta", "process_record")
_TRAIN_VARS = [
    "node_id", "port_a", "port_b", "cache_key", "batch_num", "seed_val",
    "worker_id", "retry_max", "limit_x", "limit_y", "chunk_id", "slot_num",
    "offset_a", "offset_b", "hash_pin", "code_ref", "frame_id", "zone_key",
]

_TRAIN_FILLERS = [
    (
        "def compute_stats(values, bias=1):\n"
        "    acc = 0\n"
        "    for v in values:\n"
        "        acc += (v + bias)\n"
        "    return acc\n\n"
    ),
    (
        "def clamp_vector(arr, lo=0, hi=99):\n"
        "    out = []\n"
        "    for x in arr:\n"
        "        out.append(max(lo, min(hi, x)))\n"
        "    return out\n\n"
    ),
    (
        "def merge_counts(left, right):\n"
        "    res = dict(left)\n"
        "    for k, v in right.items():\n"
        "        res[k] = res.get(k, 0) + v\n"
        "    return res\n\n"
    ),
    (
        "def filter_positive(rows):\n"
        "    kept = [r for r in rows if r > 0]\n"
        "    return len(kept)\n\n"
    ),
]

_CHAT_QA_PAIRS = [
    (
        "User: Write a Python function is_prime(n) that returns True if n is prime.\n"
        "Assistant:\n```python\ndef is_prime(n):\n    if n < 2:\n        return False\n"
        "    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n"
        "        i += 1\n    return True\n```\n"
    ),
    (
        "User: Write a Python function reverse_words(s) that reverses word order.\n"
        "Assistant:\n```python\ndef reverse_words(s):\n    return ' '.join(s.split()[::-1])\n```\n"
    ),
    (
        "User: Write a Python function binary_search(arr, target) returning index or -1.\n"
        "Assistant:\n```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n"
        "            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n"
        "        else:\n            hi = mid - 1\n    return -1\n```\n"
    ),
    (
        "User: Explain why KV-cache memory limits LLM decode speed.\n"
        "Assistant: During autoregressive decoding, each generated token must read every cached key and value vector from memory. "
        "At long contexts, memory bandwidth rather than compute becomes the bottleneck, so smaller KV caches yield faster tokens per second.\n"
    ),
    (
        "User: What is the time complexity of quicksort on average and in the worst case?\n"
        "Assistant: Quicksort runs in O(n log n) time on average with randomized pivots, and O(n^2) in the worst case when pivots are consistently unbalanced.\n"
    ),
    (
        "User: Write a Python function flatten(nested) that flattens a 2D list.\n"
        "Assistant:\n```python\ndef flatten(nested):\n    return [x for row in nested for x in row]\n```\n"
    ),
    (
        "User: What is the difference between a list and a tuple in Python?\n"
        "Assistant: A list is mutable (elements can be added, removed, or changed), whereas a tuple is immutable and hashable when its elements are hashable.\n"
    ),
    (
        "User: Write a Python function gcd(a, b) using Euclid's algorithm.\n"
        "Assistant:\n```python\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```\n"
    ),
]


# ==============================================================================
# 1. Verified Synthetic Generators (Short-Horizon Train & OOD Test)
# ==============================================================================

def gen_kv_retrieval_example(rng: random.Random, max_bytes: int = 1650) -> str:
    """Short (<= 1.65 KB) Python KV-lookup snippet strictly disjoint from passkey_v2."""
    v1, v2, v3 = rng.sample(_TRAIN_VARS, 3)
    d_len = rng.choice([3, 4, 4, 4, 5])
    lo, hi = 10 ** (d_len - 1), (10 ** d_len) - 1
    k1 = str(rng.randint(lo, hi))
    k2 = str(rng.randint(lo, hi))
    k3 = str(rng.randint(lo, hi))
    while k2 == k1:
        k2 = str(rng.randint(lo, hi))
    while k3 in (k1, k2):
        k3 = str(rng.randint(lo, hi))

    target_bytes = rng.randint(320, max_bytes)
    blocks = []
    cur_len = 0
    while cur_len < target_bytes:
        blk = rng.choice(_TRAIN_FILLERS)
        blocks.append(blk)
        cur_len += len(blk)

    # Half the time place a distractor key BEFORE target key so model learns name-matching, not pos-0 copying
    if rng.random() < 0.5 and len(blocks) >= 2:
        mid = rng.randint(1, len(blocks) - 1)
        head = f"{v3} = {k3}\n" + "".join(blocks[:mid])
        body = f"{v1} = {k1}\n" + "".join(blocks[mid:])
    else:
        head = ""
        body = f"{v1} = {k1}\n" + "".join(blocks)

    if rng.random() < 0.7:
        tail = f"\n{v2} = {k2}\n# check\nassert {v2} == {k2}\nassert {v1} == {k1}\n"
    else:
        tail = f"\n{v2} = {k2}\n# verify\nassert {v1} == {k1}\nassert {v2} == {k2}\n"
    return (head + body)[: max(128, target_bytes - len(tail))] + tail


def gen_cot_mod_chain(rng: random.Random, n_steps: int, mod: int = 10) -> Tuple[str, str, str]:
    """Returns (prompt, completion_with_leading_space, exact_answer)."""
    val = rng.randint(0, mod - 1)
    parts = [f"MOD_COT S={val};"]
    trace = []
    for _ in range(n_steps):
        op = rng.choice(["+", "-", "*"])
        k = rng.randint(1, 5)
        parts.append(f"{op}{k}")
        if op == "+":
            val = (val + k) % mod
        elif op == "-":
            val = (val - k) % mod
        else:
            val = (val * k) % mod
        trace.append(str(val))
    prompt = " ".join(parts) + " ->"
    comp = " " + " ".join(trace) + f" | ANS {val}\n"
    return prompt, comp, str(val)


def gen_cot_var_trace(rng: random.Random, n_steps: int) -> Tuple[str, str, str]:
    """Returns (prompt, completion_with_leading_space, exact_answer)."""
    vals = {"a": rng.randint(1, 9), "b": rng.randint(1, 9), "c": rng.randint(1, 9)}
    parts = [f"TRACE_COT a={vals['a']}; b={vals['b']}; c={vals['c']};"]
    trace = []
    names = ["a", "b", "c"]
    for _ in range(n_steps):
        dst = rng.choice(names)
        src = rng.choice(names)
        delta = rng.randint(1, 4)
        op = rng.choice(["+", "-"])
        vals[dst] = (vals[src] + delta) % 20 if op == "+" else (vals[src] - delta) % 20
        parts.append(f"{dst}={src}{op}{delta};")
        trace.append(f"{dst}={vals[dst]};")
    query = rng.choice(names)
    prompt = " ".join(parts) + f" out {query} ->"
    comp = " " + " ".join(trace) + f" | ANS {vals[query]}\n"
    return prompt, comp, str(vals[query])


def _lsb_carry_trace(a: int, b: int) -> Tuple[str, str]:
    """Exact LSB-first carry-chain scratchpad and reversed answer digits."""
    sa = str(a)[::-1]
    sb = str(b)[::-1]
    n = max(len(sa), len(sb))
    carry = 0
    steps = []
    out_rev = []
    for i in range(n):
        da = int(sa[i]) if i < len(sa) else 0
        db = int(sb[i]) if i < len(sb) else 0
        s = da + db + carry
        w = s % 10
        nc = s // 10
        if carry == 0:
            steps.append(f"{da}+{db}={s} w{w} c{nc}")
        else:
            steps.append(f"{da}+{db}+{carry}={s} w{w} c{nc}")
        out_rev.append(str(w))
        carry = nc
    if carry > 0:
        steps.append(f"c{carry}")
        out_rev.append(str(carry))
    rans = "".join(out_rev)
    assert int(rans[::-1]) == a + b
    return "; ".join(steps), rans


def gen_cot_radd(rng: random.Random, n_digits: int) -> Tuple[str, str, str]:
    """LSB-first reversed-operand addition (zero MSB-indexing ambiguity). Returns (prompt, comp, exact_sum_str)."""
    lo = 10 ** (n_digits - 1)
    hi = (10 ** n_digits) - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    ra, rb = str(a)[::-1], str(b)[::-1]
    trace, rans = _lsb_carry_trace(a, b)
    prompt = f"RADD {ra} + {rb} ->"
    comp = f" {trace} | RANS {rans}\n"
    return prompt, comp, str(a + b)


def gen_cot_add_msb(rng: random.Random, n_digits: int) -> Tuple[str, str, str]:
    """Natural MSB-first addition solved via explicit reverse -> LSB carry -> reverse scratchpad."""
    lo = 10 ** (n_digits - 1)
    hi = (10 ** n_digits) - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    ra, rb = str(a)[::-1], str(b)[::-1]
    trace, rans = _lsb_carry_trace(a, b)
    prompt = f"ADD_COT {a} + {b} ->"
    comp = f" rev {ra} + {rb} | {trace} | r {rans} | ANS {a + b}\n"
    return prompt, comp, str(a + b)


# ==============================================================================
# 2. Mixed Replay + SFT v3 Packed Window Builder
# ==============================================================================

def build_posttrain_v3_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_sft_windows: int = 14000,
    seed: int = 48001,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds exact (sft_windows [N_sft, seq_len], replay_windows [N_rep, seq_len]) uint16 arrays.
    All SFT retrieval examples stay strictly <= 1.65 KB and CoT examples strictly 2-4 digits / 3-4 hops.
    """
    rng = random.Random(seed)
    sep_ids = list(tokenizer.encode("\n\n").ids)
    packed: List[List[int]] = []
    cur: List[int] = []

    def _push_text(txt: str):
        nonlocal cur
        ids = list(tokenizer.encode(txt).ids)
        if len(ids) >= seq_len:
            ids = ids[: seq_len - 1]
        if len(cur) + len(ids) + len(sep_ids) > seq_len:
            if len(cur) > 0:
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
        if u < 0.36:
            # 36% of SFT (~20% overall): Diverse <= 1.65 KB Python KV retrieval
            _push_text(gen_kv_retrieval_example(rng, max_bytes=1650))
        elif u < 0.52:
            # 16% of SFT: MOD_COT (strictly 3-4 hops)
            p, c, _ = gen_cot_mod_chain(rng, rng.randint(3, 4))
            _push_text(p + c)
        elif u < 0.68:
            # 16% of SFT: TRACE_COT (strictly 3-4 hops)
            p, c, _ = gen_cot_var_trace(rng, rng.randint(3, 4))
            _push_text(p + c)
        elif u < 0.80:
            # 12% of SFT: RADD LSB-first carry (strictly 2-4 digits)
            p, c, _ = gen_cot_radd(rng, rng.randint(2, 4))
            _push_text(p + c)
        elif u < 0.90:
            # 10% of SFT: ADD_COT MSB->LSB->MSB (strictly 2-4 digits)
            p, c, _ = gen_cot_add_msb(rng, rng.randint(2, 4))
            _push_text(p + c)
        else:
            # 10% of SFT: Clean Python / CS QA
            _push_text(rng.choice(_CHAT_QA_PAIRS))

    sft_arr = np.asarray(packed[:n_sft_windows], dtype=np.uint16)

    # Disjoint replay slice from the tail of mix_500mb train shard
    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_sft_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 19)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_arr = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_arr[i] = replay_tokens[off : off + seq_len]

    return sft_arr, rep_arr


class MixedPosttrainLoader:
    """Draws deterministic 45% pretraining replay + 55% SFT v3 windows per micro-batch."""

    def __init__(self, sft_win: np.ndarray, rep_win: np.ndarray, lens_np: np.ndarray, replay_frac: float = 0.45, seed: int = 42):
        self.sft_win = sft_win
        self.rep_win = rep_win
        self.lens_np = lens_np
        self.replay_frac = float(replay_frac)
        self.rng = np.random.default_rng(seed)
        self.sft_idx = 0
        self.rep_idx = 0
        self.sft_perm = self.rng.permutation(len(sft_win))
        self.rep_perm = self.rng.permutation(len(rep_win))

    def _take(self, arr: np.ndarray, perm: np.ndarray, idx: int, k: int):
        out = []
        while k > 0:
            if idx >= len(perm):
                perm = self.rng.permutation(len(arr))
                idx = 0
            take = min(k, len(perm) - idx)
            out.append(arr[perm[idx : idx + take]])
            idx += take
            k -= take
        return np.concatenate(out, axis=0), perm, idx

    def next_batch(self, batch_size: int) -> Tuple[mx.array, int]:
        n_rep = int(round(batch_size * self.replay_frac))
        n_sft = batch_size - n_rep
        parts = []
        if n_sft > 0:
            s_b, self.sft_perm, self.sft_idx = self._take(self.sft_win, self.sft_perm, self.sft_idx, n_sft)
            parts.append(s_b)
        if n_rep > 0:
            r_b, self.rep_perm, self.rep_idx = self._take(self.rep_win, self.rep_perm, self.rep_idx, n_rep)
            parts.append(r_b)
        batch = np.concatenate(parts, axis=0).astype(np.int32)
        n_bytes = int(self.lens_np[batch[:, 1:]].sum())
        return mx.array(batch, dtype=mx.int32), n_bytes


# ==============================================================================
# 3. Fast Compiled Static-Engine Generators & Zero-Shot OOD Evaluators
# ==============================================================================

def generate_text_static(
    engine,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 160,
    stop_str: str = "\n",
    n_loops: int = 1,
) -> str:
    """Fast compiled greedy generation using StaticBReCDM6LEngine or StaticDenseB0Engine."""
    p_ids = list(tokenizer.encode(prompt).ids) or [0]
    if len(p_ids) >= engine.cap - 2:
        p_ids = p_ids[-(engine.cap - max_new_tokens - 2) :]
    lp, st = engine.prefill(mx.array([p_ids], dtype=mx.int32), n_loops=n_loops)
    nxt = int(mx.argmax(lp[0, -1, :]).item())
    gen_bytes = bytearray()

    for step in range(max_new_tokens):
        if step > 0:
            if st["offset"] >= engine.cap:
                break
            lt = engine.decode_one(nxt, st)
            nxt = int(mx.argmax(lt).item())
        raw_b = byte_level_token_to_bytes(tokenizer.id_to_token(nxt))
        gen_bytes.extend(raw_b)
        if stop_str:
            txt_so_far = bytes(gen_bytes).decode("utf-8", errors="ignore")
            if stop_str in txt_so_far:
                return txt_so_far.split(stop_str, 1)[0]
    return bytes(gen_bytes).decode("utf-8", errors="ignore")


def eval_distractor_needle_v3(
    engine,
    tokenizer: Tokenizer,
    contexts_bytes=(1024, 4096, 8192),
    n_trials: int = 32,
    seed: int = 9901,
) -> Dict[str, Dict[str, float]]:
    """
    Hard Content-Addressed Needle Retrieval (1K / 4K / 8K):
      - Places a WRONG distractor variable at position 0 (defeats pos-0 copy hacks).
      - Buries the target key (`target_pin = XXXX`) at 40% depth inside unseen filler.
      - Places a second distractor at the end and queries `assert target_pin ==`.
    """
    rng = np.random.default_rng(seed)
    unseen_filler = (
        "def verify_packet(buf, stride=4):\n"
        "    chk = 0\n"
        "    for i in range(0, len(buf), stride):\n"
        "        chk ^= buf[i]\n"
        "    return chk\n\n"
    )
    out = {}
    for ctx_b in contexts_bytes:
        ok, dig_ok, dig_tot = 0, 0, 0
        for _ in range(n_trials):
            k_wrong1 = str(int(rng.integers(1000, 10000)))
            k_target = str(int(rng.integers(1000, 10000)))
            k_wrong2 = str(int(rng.integers(1000, 10000)))
            while k_target == k_wrong1:
                k_target = str(int(rng.integers(1000, 10000)))
            while k_wrong2 in (k_wrong1, k_target):
                k_wrong2 = str(int(rng.integers(1000, 10000)))

            p0 = f"decoy_head = {k_wrong1}\n"
            needle = f"\ntarget_pin = {k_target}\n"
            tail = f"\ndecoy_tail = {k_wrong2}\n# check\nassert decoy_tail == {k_wrong2}\nassert target_pin =="
            pad_tot = max(128, ctx_b - len(p0) - len(needle) - len(tail))
            pad_pre = int(0.40 * pad_tot)
            pad_post = pad_tot - pad_pre
            f_pre = (unseen_filler * ((pad_pre // len(unseen_filler)) + 2))[:pad_pre]
            f_post = (unseen_filler * ((pad_post // len(unseen_filler)) + 2))[:pad_post]
            prompt = p0 + f_pre + needle + f_post + tail

            pred_txt = generate_text_static(engine, tokenizer, prompt, max_new_tokens=8, stop_str="\n").strip()
            pred_digs = "".join(ch for ch in pred_txt if ch.isdigit())[:4]
            if pred_digs == k_target:
                ok += 1
            for a, b in zip(k_target, pred_digs):
                if a == b:
                    dig_ok += 1
            dig_tot += 4
        out[f"{ctx_b // 1024}K"] = {
            "greedy_em_pct": round(100.0 * ok / max(1, n_trials), 1),
            "digit_acc_pct": round(100.0 * dig_ok / max(1, dig_tot), 1),
            "n_trials": n_trials,
        }
    return out


def eval_cot_ood_suite_v3(
    engine,
    tokenizer: Tokenizer,
    n_per_task: int = 50,
    seed: int = 77701,
) -> Dict[str, Any]:
    """
    Evaluates both ID (3-4 hops / 3-4 digits) and strict OOD (6-9 hops / 6-8 digits) CoT exact match
    across MOD_COT, TRACE_COT, RADD (LSB-first carry), and ADD_COT (MSB->LSB->MSB).
    """
    rng = random.Random(seed)
    res: Dict[str, Any] = {}
    for split, hop_lo, hop_hi, dig_lo, dig_hi in [
        ("id", 3, 4, 3, 4),
        ("ood", 6, 9, 6, 8),
    ]:
        split_res: Dict[str, float] = {}
        # 1. MOD_COT
        ok = 0
        for _ in range(n_per_task):
            p, _, ans = gen_cot_mod_chain(rng, rng.randint(hop_lo, hop_hi))
            out = generate_text_static(engine, tokenizer, p, max_new_tokens=48, stop_str="\n")
            pred = out.split("ANS")[-1].strip() if "ANS" in out else ""
            if pred == ans:
                ok += 1
        split_res["mod_cot"] = round(100.0 * ok / n_per_task, 1)

        # 2. TRACE_COT
        ok = 0
        for _ in range(n_per_task):
            p, _, ans = gen_cot_var_trace(rng, rng.randint(hop_lo, hop_hi))
            out = generate_text_static(engine, tokenizer, p, max_new_tokens=80, stop_str="\n")
            pred = out.split("ANS")[-1].strip() if "ANS" in out else ""
            if pred == ans:
                ok += 1
        split_res["trace_cot"] = round(100.0 * ok / n_per_task, 1)

        # 3. RADD (LSB-first carry)
        ok = 0
        for _ in range(n_per_task):
            p, _, ans = gen_cot_radd(rng, rng.randint(dig_lo, dig_hi))
            out = generate_text_static(engine, tokenizer, p, max_new_tokens=160, stop_str="\n")
            if "RANS" in out:
                rans = "".join(ch for ch in out.split("RANS")[-1].strip() if ch.isdigit())
                if rans and rans[::-1] == ans:
                    ok += 1
        split_res["radd_lsb"] = round(100.0 * ok / n_per_task, 1)

        # 4. ADD_COT (MSB -> LSB -> MSB)
        ok = 0
        for _ in range(n_per_task):
            p, _, ans = gen_cot_add_msb(rng, rng.randint(dig_lo, dig_hi))
            out = generate_text_static(engine, tokenizer, p, max_new_tokens=190, stop_str="\n")
            pred = "".join(ch for ch in out.split("ANS")[-1].strip() if ch.isdigit()) if "ANS" in out else ""
            if pred == ans:
                ok += 1
        split_res["add_msb_cot"] = round(100.0 * ok / n_per_task, 1)

        split_res["mean_em_pct"] = round(
            0.25 * (split_res["mod_cot"] + split_res["trace_cot"] + split_res["radd_lsb"] + split_res["add_msb_cot"]), 1
        )
        res[split] = split_res
    return res
