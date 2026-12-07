"""
Milestone 71B — Untargeted Public Benchmarks & Disjoint RULER-lite Suite (brec/eval_untargeted.py):
  1. Untargeted external zero-shot benchmarks (never mirrored by M67/M69 synthetic styles):
       - ARC-Challenge (allenai/ai2_arc, test, n=1172)
       - OpenBookQA    (allenai/openbookqa, test, n=500)
       - BoolQ         (google/boolq, validation, n=1000)
  2. Disjoint RULER-lite long-context tests with Wilson 95% CIs:
       - MK-NIAH (4 distractors + 1 target, 4K -> 32K, n=32)
       - 2-Hop Variable Tracking (4K -> 16K, n=32)
"""
from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Tuple

from datasets import load_dataset
from tokenizers import Tokenizer

from brec.posttrain_v4_qa import STOP_MARKER, format_qa_prompt, generate_qa_static
from brec.public_eval import _eval_mc_items

# 100% disjoint from _TRAIN_DOC_* and _EVAL_DOC_* in posttrain_v4_qa.py
_RULER_CODENAMES = [
    "helios_gate", "cobalt_prism", "veridian_lock", "solstice_node",
    "quartz_harbor", "meridian_seal", "obsidian_flux", "aurora_bridge",
    "zephyr_vault", "trident_pulse", "citadel_crest", "polaris_drift",
]

_RULER_FILLER = [
    "High-altitude balloon sondes measured stratospheric ozone gradients above the central plateau.",
    "Geophysical teams catalogued basaltic strata exposed along the eastern canyon escarpment.",
    "Historical horologists restored brass escapement assemblies from municipal clock towers.",
    "Agronomy bulletins compared drought-tolerant barley cultivars across semiarid valley plots.",
    "Acoustic oceanographers logged seasonal migration patterns near deep hydrothermal vents.",
    "Structural metallurgists inspected riveted truss joints on century-old railway viaducts.",
]

_VT_VARS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
    "gamma", "hotel", "indigo", "juliet", "kilo", "lima",
]


def wilson_ci95(k: int, n: int) -> Tuple[float, float, float]:
    """Returns (pct, lo_pct, hi_pct) for k successes out of n Bernoulli trials (95% Wilson CI)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / float(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(100.0 * p, 2), round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1)


def eval_arc_challenge(model, tokenizer: Tokenizer, max_items: int = 0) -> Dict[str, Any]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        choices = [(prompt, " " + t.strip()) for t in texts]
        items.append((choices, gold))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_openbookqa(model, tokenizer: Tokenizer, max_items: int = 0) -> Dict[str, Any]:
    ds = load_dataset("allenai/openbookqa", "main", split="test")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        prompt = f"Question: {row['question_stem'].strip()}\nAnswer:"
        choices = [(prompt, " " + t.strip()) for t in texts]
        items.append((choices, gold))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_boolq(model, tokenizer: Tokenizer, max_items: int = 1000) -> Dict[str, Any]:
    ds = load_dataset("google/boolq", split="validation")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        passage = row["passage"].strip()[:1200]
        q = row["question"].strip()
        q_s = q if q.endswith("?") else (q + "?")
        prompt = f"Passage: {passage}\nQuestion: {q_s}\nAnswer:"
        gold = 1 if bool(row["answer"]) else 0
        items.append(([(prompt, " no"), (prompt, " yes")], gold))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def run_untargeted_public_suite(model, tokenizer: Tokenizer, label: str = "") -> Dict[str, Any]:
    t0 = time.perf_counter()
    arc_c = eval_arc_challenge(model, tokenizer, max_items=0)
    obqa = eval_openbookqa(model, tokenizer, max_items=0)
    boolq = eval_boolq(model, tokenizer, max_items=1000)
    avg_bn = round((arc_c["acc_norm_pct"] + obqa["acc_norm_pct"] + boolq["acc_pct"]) / 3.0, 2)
    dt = round(time.perf_counter() - t0, 1)
    print(
        f"  [Untargeted {label}] ARC-C={arc_c['acc_pct']:.2f}% (BN={arc_c['acc_norm_pct']:.2f}%) | "
        f"OBQA={obqa['acc_pct']:.2f}% (BN={obqa['acc_norm_pct']:.2f}%) | "
        f"BoolQ={boolq['acc_pct']:.2f}% | 3-Task Avg={avg_bn:.2f}% ({dt}s)"
    )
    return {
        "arc_challenge": arc_c,
        "openbookqa": obqa,
        "boolq_1k": boolq,
        "untargeted_3_avg": avg_bn,
    }


def eval_ruler_mk_niah(
    engine,
    tokenizer: Tokenizer,
    contexts_bytes: Tuple[int, ...] = (4096, 8192, 16384, 32768),
    n_trials: int = 32,
    n_distractors: int = 4,
    seed: int = 71300,
) -> Dict[str, Dict[str, Any]]:
    """Disjoint Multi-Key Needle-in-a-Haystack (4 distractors + 1 target) with Wilson 95% CI."""
    rng = random.Random(seed)
    out: Dict[str, Dict[str, Any]] = {}
    for ctx_b in contexts_bytes:
        tag = f"{ctx_b // 1024}K"
        ok = 0
        sample = ""
        for t in range(n_trials):
            keys = rng.sample(_RULER_CODENAMES, n_distractors + 1)
            vals = [str(rng.randint(10000, 99999)) for _ in range(n_distractors + 1)]
            while len(set(vals)) < len(vals):
                vals = [str(rng.randint(10000, 99999)) for _ in range(n_distractors + 1)]
            target_idx = rng.randint(0, n_distractors)
            tk, tv = keys[target_idx], vals[target_idx]
            decoys = [vals[j] for j in range(len(vals)) if j != target_idx]

            n_slots = len(keys)
            seg_target = max(120, (ctx_b - 320) // (n_slots + 1))
            lines: List[str] = []
            for idx_k in range(n_slots):
                cur = 0
                while cur < seg_target:
                    s = rng.choice(_RULER_FILLER)
                    lines.append(s)
                    cur += len(s) + 1
                lines.append(f"Registry entry {keys[idx_k]}: code is {vals[idx_k]}.")
            cur = 0
            while cur < seg_target:
                s = rng.choice(_RULER_FILLER)
                lines.append(s)
                cur += len(s) + 1

            prompt = format_qa_prompt(
                "Document:\n"
                + "\n".join(lines)
                + f"\n\nQuestion: What is the 5-digit code for {tk}?"
            )
            ans = generate_qa_static(engine, tokenizer, prompt, max_new_tokens=32, stop_str=STOP_MARKER)
            hit = (tv in ans) and all(dv not in ans for dv in decoys)
            if hit:
                ok += 1
            if t == 0:
                sample = f"Q({tk}, truth={tv}) -> {ans}"
        em, lo, hi = wilson_ci95(ok, n_trials)
        out[tag] = {"em_pct": em, "ci95_lo": lo, "ci95_hi": hi, "ok": ok, "n": n_trials, "sample": sample}
    return out


def eval_ruler_var_tracking_2hop(
    engine,
    tokenizer: Tokenizer,
    contexts_bytes: Tuple[int, ...] = (4096, 8192, 16384),
    n_trials: int = 32,
    seed: int = 71400,
) -> Dict[str, Dict[str, Any]]:
    """Disjoint 2-Hop Variable Tracking (v0 = num -> v1 = v0 -> v2 = v1) with decoy chain."""
    rng = random.Random(seed)
    out: Dict[str, Dict[str, Any]] = {}
    for ctx_b in contexts_bytes:
        tag = f"{ctx_b // 1024}K"
        ok = 0
        sample = ""
        for t in range(n_trials):
            vs = rng.sample(_VT_VARS, 6)
            v0, v1, v2, d0, d1, d2 = vs
            tv = str(rng.randint(1000, 9999))
            dv = str(rng.randint(1000, 9999))
            while dv == tv:
                dv = str(rng.randint(1000, 9999))

            events = [
                f"Assign {d0} = {dv}.",
                f"Assign {v0} = {tv}.",
                f"Assign {d1} = {d0}.",
                f"Assign {v1} = {v0}.",
                f"Assign {d2} = {d1}.",
                f"Assign {v2} = {v1}.",
            ]
            seg_target = max(100, (ctx_b - 280) // (len(events) + 1))
            lines: List[str] = []
            for ev in events:
                cur = 0
                while cur < seg_target:
                    s = rng.choice(_RULER_FILLER)
                    lines.append(s)
                    cur += len(s) + 1
                lines.append(ev)
            cur = 0
            while cur < seg_target:
                s = rng.choice(_RULER_FILLER)
                lines.append(s)
                cur += len(s) + 1

            prompt = format_qa_prompt(
                "Notes:\n"
                + "\n".join(lines)
                + f"\n\nQuestion: Following the assignments, what numeric value does {v2} hold?"
            )
            ans = generate_qa_static(engine, tokenizer, prompt, max_new_tokens=32, stop_str=STOP_MARKER)
            hit = (tv in ans) and (dv not in ans)
            if hit:
                ok += 1
            if t == 0:
                sample = f"Q({v2}<-{v1}<-{v0}={tv}) -> {ans}"
        em, lo, hi = wilson_ci95(ok, n_trials)
        out[tag] = {"em_pct": em, "ci95_lo": lo, "ci95_hi": hi, "ok": ok, "n": n_trials, "sample": sample}
    return out
