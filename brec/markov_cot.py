"""
Milestone 49 — Strictly Local Length-Invariant Markov Tape-Popping CoT (brec/markov_cot.py):
Eliminates the 4-step stop prior discovered in Milestone 48 by making every reasoning transition
a pure local Markov state update that pops one digit/op from the remaining tape and terminates
ONLY when the remaining tape hits the empty sentinel ('+' or '?q'):
  1. POP_ADD (1-4d train -> 6-8d & 10-12d OOD):
       POP_ADD 9284+5937 => 9+5+0=14 | 284+937 c1 o4; 2+9+1=12 | 84+37 c1 o42; ... | + c1 o4222; c1 | DONE 42221
  2. POP_MOD (1-4h train -> 6-9h & 10-12h OOD):
       POP_MOD 3 | +4 *2 +7 => 3+4=7 | *2 +7; 7*2=4 | +7; 4+7=1 | DONE 1
  3. POP_TRACE (1-4h train -> 6-9h OOD):
       POP_TRACE a=2 b=5 c=1 | a=b+1 b=a+2 ?b => a=6 b=5 c=1 | b=a+2 ?b; a=6 b=8 c=1 | ?b DONE 8
Uses '=>' delimiter (zero collision with base '-> <digit>' pretraining tasks) and trains on lengths 1..4
so the model sees termination at every length and learns the true sentinel stop condition.
"""
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer

from brec.posttrain_v3 import gen_kv_retrieval_example, generate_text_static


def gen_pop_add(rng: random.Random, d_a: int, d_b: int) -> Tuple[str, str, str]:
    """Returns (prompt, completion_with_leading_space, exact_msb_sum_str)."""
    lo_a, hi_a = (1 if d_a == 1 else 10 ** (d_a - 1)), (10 ** d_a) - 1
    lo_b, hi_b = (1 if d_b == 1 else 10 ** (d_b - 1)), (10 ** d_b) - 1
    a = rng.randint(lo_a, hi_a)
    b = rng.randint(lo_b, hi_b)
    ra = str(a)[::-1]
    rb = str(b)[::-1]
    prompt = f"POP_ADD {ra}+{rb} =>"

    c = 0
    out_rev = ""
    steps: List[str] = []
    cur_a, cur_b = ra, rb
    while cur_a or cur_b:
        da = int(cur_a[0]) if cur_a else 0
        db = int(cur_b[0]) if cur_b else 0
        cur_a = cur_a[1:] if cur_a else ""
        cur_b = cur_b[1:] if cur_b else ""
        s = da + db + c
        w = s % 10
        nc = s // 10
        out_rev += str(w)
        steps.append(f"{da}+{db}+{c}={s} | {cur_a}+{cur_b} c{nc} o{out_rev}")
        c = nc

    if c > 0:
        out_rev += str(c)
        comp = " " + "; ".join(steps) + f"; c{c} | DONE {out_rev}\n"
    else:
        comp = " " + "; ".join(steps) + f" | DONE {out_rev}\n"

    assert int(out_rev[::-1]) == a + b
    return prompt, comp, str(a + b)


def gen_pop_mod(rng: random.Random, n_steps: int, mod: int = 10) -> Tuple[str, str, str]:
    """Returns (prompt, completion_with_leading_space, exact_answer_str)."""
    val = rng.randint(0, mod - 1)
    ops: List[Tuple[str, int]] = [(rng.choice(["+", "-", "*"]), rng.randint(1, 5)) for _ in range(n_steps)]
    ops_str = " ".join(f"{op}{k}" for op, k in ops)
    prompt = f"POP_MOD {val} | {ops_str} =>"

    steps: List[str] = []
    cur = val
    for idx, (op, k) in enumerate(ops):
        if op == "+":
            nv = (cur + k) % mod
        elif op == "-":
            nv = (cur - k) % mod
        else:
            nv = (cur * k) % mod
        rem = " ".join(f"{o}{v}" for o, v in ops[idx + 1 :])
        if rem:
            steps.append(f"{cur}{op}{k}={nv} | {rem}")
        else:
            steps.append(f"{cur}{op}{k}={nv} | DONE {nv}")
        cur = nv

    comp = " " + "; ".join(steps) + "\n"
    return prompt, comp, str(cur)


def gen_pop_trace(rng: random.Random, n_steps: int) -> Tuple[str, str, str]:
    """Returns (prompt, completion_with_leading_space, exact_answer_str)."""
    vals = {"a": rng.randint(1, 9), "b": rng.randint(1, 9), "c": rng.randint(1, 9)}
    names = ["a", "b", "c"]
    instrs: List[Tuple[str, str, str, int]] = [
        (rng.choice(names), rng.choice(names), rng.choice(["+", "-"]), rng.randint(1, 4))
        for _ in range(n_steps)
    ]
    query = rng.choice(names)
    instr_str = " ".join(f"{d}={s}{op}{k}" for d, s, op, k in instrs)
    prompt = f"POP_TRACE a={vals['a']} b={vals['b']} c={vals['c']} | {instr_str} ?{query} =>"

    steps: List[str] = []
    for idx, (dst, src, op, k) in enumerate(instrs):
        vals[dst] = (vals[src] + k) % 20 if op == "+" else (vals[src] - k) % 20
        rem = " ".join(f"{d}={s}{o}{v}" for d, s, o, v in instrs[idx + 1 :])
        state_s = f"a={vals['a']} b={vals['b']} c={vals['c']}"
        if rem:
            steps.append(f"{state_s} | {rem} ?{query}")
        else:
            steps.append(f"{state_s} | ?{query} DONE {vals[query]}")

    comp = " " + "; ".join(steps) + "\n"
    return prompt, comp, str(vals[query])


def build_markov_cot_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_sft_windows: int = 12000,
    seed: int = 49001,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Packs strictly short-horizon Markov Tape-Popping CoT (1-4 digits / 1-4 hops) +
    short (<= 1.65 KB) KV-retrieval examples into uint16 windows.
    """
    rng = random.Random(seed)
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
        if u < 0.34:
            # POP_ADD: strictly 1..4 digits (30% mismatched lengths to teach independent tape exhaustion)
            da = rng.randint(1, 4)
            db = rng.randint(1, 4) if rng.random() < 0.35 else da
            p, c, _ = gen_pop_add(rng, da, db)
            _push(p + c)
        elif u < 0.59:
            # POP_MOD: strictly 1..4 hops
            p, c, _ = gen_pop_mod(rng, rng.randint(1, 4))
            _push(p + c)
        elif u < 0.84:
            # POP_TRACE: strictly 1..4 hops
            p, c, _ = gen_pop_trace(rng, rng.randint(1, 4))
            _push(p + c)
        else:
            # 16% of SFT: retain 100% 8 KB KV retrieval skill
            _push(gen_kv_retrieval_example(rng, max_bytes=1650))

    sft_arr = np.asarray(packed[:n_sft_windows], dtype=np.uint16)

    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_sft_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 31)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_arr = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_arr[i] = replay_tokens[off : off + seq_len]

    return sft_arr, rep_arr


def eval_markov_ood_suite(
    engine,
    tokenizer: Tokenizer,
    n_per_task: int = 40,
    seed: int = 88801,
) -> Dict[str, Any]:
    """
    Evaluates strict ID (3-4), OOD (6-8d / 6-9h), and EXTREME OOD (10-12d / 10-12h) exact match.
    """
    rng = random.Random(seed)
    out: Dict[str, Any] = {}

    for split, d_lo, d_hi, h_lo, h_hi, max_tok_add, max_tok_hop in [
        ("id_3_4", 3, 4, 3, 4, 140, 120),
        ("ood_6_9", 6, 8, 6, 9, 280, 260),
        ("extreme_10_12", 10, 12, 10, 12, 460, 380),
    ]:
        sres: Dict[str, Any] = {}

        # POP_ADD
        ok = 0
        sample_add = ""
        for i in range(n_per_task):
            d = rng.randint(d_lo, d_hi)
            p, _, ans = gen_pop_add(rng, d, d)
            gen = generate_text_static(engine, tokenizer, p, max_new_tokens=max_tok_add, stop_str="\n")
            if i == 0:
                sample_add = f"{p} {gen.strip()} [truth={ans}]"
            if "DONE" in gen:
                rans = "".join(ch for ch in gen.split("DONE")[-1].strip() if ch.isdigit())
                if rans and rans[::-1] == ans:
                    ok += 1
        sres["pop_add_em"] = round(100.0 * ok / n_per_task, 1)

        # POP_MOD
        ok = 0
        sample_mod = ""
        for i in range(n_per_task):
            p, _, ans = gen_pop_mod(rng, rng.randint(h_lo, h_hi))
            gen = generate_text_static(engine, tokenizer, p, max_new_tokens=max_tok_hop, stop_str="\n")
            if i == 0:
                sample_mod = f"{p} {gen.strip()} [truth={ans}]"
            if "DONE" in gen and gen.split("DONE")[-1].strip() == ans:
                ok += 1
        sres["pop_mod_em"] = round(100.0 * ok / n_per_task, 1)

        # POP_TRACE
        ok = 0
        sample_tr = ""
        for i in range(n_per_task):
            p, _, ans = gen_pop_trace(rng, rng.randint(h_lo, h_hi))
            gen = generate_text_static(engine, tokenizer, p, max_new_tokens=max_tok_hop, stop_str="\n")
            if i == 0:
                sample_tr = f"{p} {gen.strip()} [truth={ans}]"
            if "DONE" in gen and gen.split("DONE")[-1].strip() == ans:
                ok += 1
        sres["pop_trace_em"] = round(100.0 * ok / n_per_task, 1)

        sres["mean_em"] = round((sres["pop_add_em"] + sres["pop_mod_em"] + sres["pop_trace_em"]) / 3.0, 1)
        sres["samples"] = {"add": sample_add, "mod": sample_mod, "trace": sample_tr}
        out[split] = sres
    return out
