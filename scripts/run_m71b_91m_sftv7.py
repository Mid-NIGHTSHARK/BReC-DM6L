"""
Milestone 71B — Clean SFT v7 for BReC-DM6L-v2-91M-Instruct (~24 min total):
Fixes all methodological & training flaws audited in M70-M71A:
  1. Strict Assistant-Only Loss Masking (ZERO gradient on prompt headers & synthetic filler prose).
  2. Organic 3.5 KB - 5.8 KB (L=2048) multi-decoy curriculum (15% of SFT steps, strictly disjoint
     _TRAIN_DOC_* schema) + dedicated wd=0.0 Adam(lr=2.5e-3) on the 24 scalar ssmax_s params so
     global_2/4.ssmax_s learns real long-context sharpness organically (ZERO post-hoc test hacking).
  3. Clean un-hacked optimizer routing (removes M70's post-optimizer WD-coupling hack) + 50%
     mix_1500mb pretraining replay with full NTP + Z-loss + Soft-MTP.
  4. High-power held-out eval (n=64 DocQA, n=32 DistractorNeedle, Wilson 95% CIs) + brand-new
     untargeted public benchmarks (ARC-Challenge, OpenBookQA, BoolQ-1k) + disjoint RULER-lite
     (MK-NIAH & 2-Hop Variable Tracking) compared head-to-head against 61M SFT v5, 91M Base, & 91M SFT v6.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine, build_dm6l_v2_50m_model
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.eval_untargeted import (
    eval_ruler_mk_niah,
    eval_ruler_var_tracking_2hop,
    run_untargeted_public_suite,
    wilson_ci95,
)
from brec.eval_v2 import bench_compiled_decode_v2, eval_algo_v2, eval_passkey_v2
from brec.posttrain_v3 import eval_distractor_needle_v3, gen_kv_retrieval_example
from brec.posttrain_v4_qa import (
    STOP_MARKER,
    _BUILTIN_SYSTEMS_QA,
    _TRAIN_DOC_FILLER,
    _TRAIN_DOC_KEYS,
    eval_doc_qa_long_context,
    format_qa_prompt,
    generate_qa_static,
)
from brec.public_eval import run_public_benchmark_suite
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import ALGO_CLEAN_1500M, eval_shard_bpb_exact
from scripts.run_m67_active_bridge_shootout import GROW_D_TOTAL, measure_engram_wakeup
from scripts.run_m70_91m_sftv6 import BASE_91M_CKPT, _load_clean_sft_v6_pools

OUT_DIR = Path("runs/m71b_91m_sftv7")
LONG_SEQ_LEN = 2048  # ~5.8 KB organic curriculum (16K/32K remain 2.8x-5.6x zero-shot extrapolation)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def encode_masked_pair(tokenizer: Tokenizer, prompt_str: str, response_str: str) -> Tuple[List[int], List[int]]:
    """Encodes (prompt, response) with exact boundary-safe assistant-only loss mask."""
    p_ids = list(tokenizer.encode(prompt_str).ids)
    full_ids = list(tokenizer.encode(prompt_str + response_str).ids)
    k = 0
    lim = min(len(p_ids), len(full_ids))
    while k < lim and p_ids[k] == full_ids[k]:
        k += 1
    mask = [0] * k + [1] * (len(full_ids) - k)
    return full_ids, mask


def gen_train_doc_qa_pair(
    rng: random.Random,
    min_bytes: int = 400,
    max_bytes: int = 1650,
    n_decoys: int = 1,
) -> Tuple[str, str]:
    """Strictly training-only DocQA returning (prompt, assistant_response) for exact loss masking."""
    n_keys = min(len(_TRAIN_DOC_KEYS), n_decoys + 1)
    keys = rng.sample(_TRAIN_DOC_KEYS, n_keys)
    vals: List[str] = []
    while len(vals) < n_keys:
        v = str(rng.randint(1000, 9999))
        if v not in vals:
            vals.append(v)
    t_idx = rng.randint(0, n_keys - 1)
    tk, tv = keys[t_idx], vals[t_idx]

    target_bytes = rng.randint(min_bytes, max(min_bytes + 64, max_bytes - 220))
    seg_bytes = max(80, target_bytes // (n_keys + 1))
    lines: List[str] = []
    for i in range(n_keys):
        cur = 0
        while cur < seg_bytes:
            s = rng.choice(_TRAIN_DOC_FILLER)
            lines.append(s)
            cur += len(s) + 1
        lines.append(f"[CONFIG] {keys[i]} = {vals[i]}")
    cur = 0
    while cur < seg_bytes:
        s = rng.choice(_TRAIN_DOC_FILLER)
        lines.append(s)
        cur += len(s) + 1

    user_msg = "Document:\n" + "\n".join(lines) + f"\n\nQuestion: What is the numeric value of {tk}?"
    prompt = format_qa_prompt(user_msg)
    resp = f"The numeric value of {tk} is {tv}.\n{STOP_MARKER}\n"
    return prompt, resp


def split_kv_retrieval_pair(rng: random.Random, max_bytes: int = 1650) -> Tuple[str, str]:
    txt = gen_kv_retrieval_example(rng, max_bytes=max_bytes)
    for marker in ("# check\n", "# verify\n"):
        idx = txt.find(marker)
        if idx >= 0:
            split_at = idx + len(marker)
            return txt[:split_at], txt[split_at:]
    # Fallback: mask first 80%
    cut = int(len(txt) * 0.8)
    return txt[:cut], txt[cut:]


def build_sft_v7_masked_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_short_windows: int = 10000,
    n_long_windows: int = 600,
    seed: int = 71001,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Builds assistant-only masked short (seq_len) + organic long (LONG_SEQ_LEN) SFT windows + replay."""
    rng = random.Random(seed)
    py_pool, gen_pool = _load_clean_sft_v6_pools()
    sep_ids = list(tokenizer.encode("\n\n").ids)

    packed_ids: List[List[int]] = []
    packed_msk: List[List[int]] = []
    cur_ids: List[int] = []
    cur_msk: List[int] = []

    def _push_pair(prompt_s: str, resp_s: str):
        nonlocal cur_ids, cur_msk
        ids, msk = encode_masked_pair(tokenizer, prompt_s, resp_s)
        if len(ids) >= seq_len:
            # Keep the tail so the assistant response is never truncated away!
            ids = ids[-seq_len:]
            msk = msk[-seq_len:]
        if len(cur_ids) + len(ids) + len(sep_ids) > seq_len:
            if cur_ids and sum(cur_msk) > 0:
                pad_need = seq_len - len(cur_ids)
                if pad_need > 0:
                    pad = (sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))[:pad_need]
                    cur_ids.extend(pad)
                    cur_msk.extend([0] * pad_need)
                packed_ids.append(cur_ids[:seq_len])
                packed_msk.append(cur_msk[:seq_len])
            cur_ids = list(ids)
            cur_msk = list(msk)
        else:
            if cur_ids:
                cur_ids.extend(sep_ids)
                cur_msk.extend([0] * len(sep_ids))
            cur_ids.extend(ids)
            cur_msk.extend(msk)

    while len(packed_ids) < n_short_windows:
        u = rng.random()
        if u < 0.30:
            p, r = gen_train_doc_qa_pair(rng, min_bytes=400, max_bytes=1650, n_decoys=rng.choice([1, 2]))
            _push_pair(p, r)
        elif u < 0.58:
            p, r = split_kv_retrieval_pair(rng, max_bytes=1650)
            _push_pair(p, r)
        elif u < 0.84:
            q, a = rng.choice(py_pool) if (py_pool and rng.random() < 0.94) else rng.choice(_BUILTIN_SYSTEMS_QA)
            _push_pair(format_qa_prompt(q), f"{a.strip()}\n{STOP_MARKER}\n")
        else:
            q, a = rng.choice(gen_pool) if (gen_pool and rng.random() < 0.90) else rng.choice(_BUILTIN_SYSTEMS_QA)
            _push_pair(format_qa_prompt(q), f"{a.strip()}\n{STOP_MARKER}\n")

    sft_ids = np.asarray(packed_ids[:n_short_windows], dtype=np.uint16)
    sft_msk = np.asarray(packed_msk[:n_short_windows], dtype=np.uint8)

    # Organic 3.5 KB - 5.8 KB (LONG_SEQ_LEN=2048) multi-decoy curriculum windows (strictly _TRAIN_DOC_*)
    long_ids_l: List[List[int]] = []
    long_msk_l: List[List[int]] = []
    for _ in range(n_long_windows):
        if rng.random() < 0.70:
            p, r = gen_train_doc_qa_pair(rng, min_bytes=3400, max_bytes=5600, n_decoys=rng.choice([2, 3, 4]))
        else:
            p, r = split_kv_retrieval_pair(rng, max_bytes=5400)
        ids, msk = encode_masked_pair(tokenizer, p, r)
        if len(ids) > LONG_SEQ_LEN:
            ids = ids[-LONG_SEQ_LEN:]
            msk = msk[-LONG_SEQ_LEN:]
        elif len(ids) < LONG_SEQ_LEN:
            pad_need = LONG_SEQ_LEN - len(ids)
            pad = (sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))[:pad_need]
            ids.extend(pad)
            msk.extend([0] * pad_need)
        long_ids_l.append(ids)
        long_msk_l.append(msk)
    long_ids = np.asarray(long_ids_l, dtype=np.uint16)
    long_msk = np.asarray(long_msk_l, dtype=np.uint8)

    # Pretraining replay windows (deterministic disjoint epoch slice from tail of mix_1500mb train)
    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_short_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 71)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_ids = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_ids[i] = replay_tokens[off : off + seq_len]

    stats = {
        "py_pool_size": len(py_pool),
        "gen_pool_size": len(gen_pool),
        "short_windows": int(len(sft_ids)),
        "long_windows": int(len(long_ids)),
        "short_assistant_token_pct": round(100.0 * float(sft_msk.mean()), 2),
        "long_assistant_token_pct": round(100.0 * float(long_msk.mean()), 2),
    }
    return sft_ids, sft_msk, long_ids, long_msk, rep_ids, stats


def compute_masked_sft_loss(
    model,
    token_ids: mx.array,
    loss_mask: mx.array,
    use_checkpoint: bool = False,
) -> Tuple[mx.array, mx.array]:
    """Assistant-only cross-entropy + masked Z-loss (zero gradient on masked prompt/filler tokens)."""
    h, e_eff = model.forward_hidden(token_ids, use_checkpoint=use_checkpoint)
    targets = token_ids[:, 1:]
    t_mask = loss_mask[:, 1:].astype(mx.float32)
    logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, targets, reduction="none").astype(mx.float32)
    denom = mx.maximum(mx.sum(t_mask), 1.0)
    ce_mean = mx.sum(ce * t_mask) / denom
    total = ce_mean
    if getattr(model, "z_loss_weight", 0.0) > 0.0:
        lse = mx.logsumexp(logits, axis=-1).astype(mx.float32)
        total = total + model.z_loss_weight * (mx.sum((lse * lse) * t_mask) / denom)
    return total, ce_mean


def _zero_ssmax_grads(g_tree: Any) -> Any:
    """Zeroes ssmax_s inside main grad tree so opt_ssmax owns ssmax_s exclusively (zero double-step)."""
    out = dict(g_tree)
    for gk in ("global_2", "global_4"):
        if gk in out and isinstance(out[gk], dict) and "ssmax_s" in out[gk]:
            sub = dict(out[gk])
            sub["ssmax_s"] = mx.zeros_like(sub["ssmax_s"])
            out[gk] = sub
    return out


def _read_ssmax_means(master: Dict[str, Any]) -> Tuple[float, float]:
    g2 = float(np.mean(np.log1p(np.exp(np.array(master["global_2"]["ssmax_s"].astype(mx.float32))))))
    g4 = float(np.mean(np.log1p(np.exp(np.array(master["global_4"]["ssmax_s"].astype(mx.float32))))))
    return round(g2, 3), round(g4, 3)


def eval_model_rigorous(
    label: str,
    model,
    tok: Tokenizer,
    vc: np.ndarray,
    ve: np.ndarray,
    lens_mx: mx.array,
    seq_len: int,
    run_full_public: bool = True,
    run_demos: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[{_ts()}] === RIGOROUS EVAL: {label} ===")
    c2k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    e2k = eval_shard_bpb_exact(model, ve, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    c8k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=2400, max_seqs=64, batch_size=2)
    c16k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=4800, max_seqs=32, batch_size=1)
    algo = eval_algo_v2(model, tok, ALGO_CLEAN_1500M, max_samples=200)

    eng32 = build_dm6l_v2_50m_engine(model, global_cap=13312)
    # High-power held-out seeds (n=64 DocQA, n=32 DistractorNeedle)
    dq64 = eval_doc_qa_long_context(eng32, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=64, seed=71100)
    for tag in ("1K", "4K", "8K", "16K", "32K"):
        k_ok = int(round(dq64[tag]["em_pct"] * 64.0 / 100.0))
        em, lo, hi = wilson_ci95(k_ok, 64)
        dq64[tag]["ci95_lo"] = lo
        dq64[tag]["ci95_hi"] = hi
    dn32 = eval_distractor_needle_v3(eng32, tok, contexts_bytes=(8192, 16384, 32768), n_trials=32, seed=71200)
    mk_niah = eval_ruler_mk_niah(eng32, tok, contexts_bytes=(4096, 8192, 16384, 32768), n_trials=32, seed=71300)
    vt_2hop = eval_ruler_var_tracking_2hop(eng32, tok, contexts_bytes=(4096, 8192, 16384), n_trials=32, seed=71400)

    print(
        f"  [HeldOut n=64 DocQA] 8K={dq64['8K']['em_pct']:.1f}% | "
        f"16K={dq64['16K']['em_pct']:.1f}% [{dq64['16K']['ci95_lo']}-{dq64['16K']['ci95_hi']}] | "
        f"32K={dq64['32K']['em_pct']:.1f}% [{dq64['32K']['ci95_lo']}-{dq64['32K']['ci95_hi']}] | "
        f"DN32K={dn32['32K']['greedy_em_pct']:.1f}%"
    )
    print(
        f"  [RULER-lite n=32   ] MK-NIAH 4K={mk_niah['4K']['em_pct']:.1f}% 8K={mk_niah['8K']['em_pct']:.1f}% "
        f"16K={mk_niah['16K']['em_pct']:.1f}% 32K={mk_niah['32K']['em_pct']:.1f}% | "
        f"VT-2Hop 4K={vt_2hop['4K']['em_pct']:.1f}% 8K={vt_2hop['8K']['em_pct']:.1f}% 16K={vt_2hop['16K']['em_pct']:.1f}%"
    )

    untargeted = run_untargeted_public_suite(model, tok, label=label)

    pub = None
    qa5 = None
    pk48 = None
    dec8k = None
    demos = None
    if run_full_public:
        pk48 = eval_passkey_v2(model, tok, lens_mx, engine=eng32, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
        pub_raw = run_public_benchmark_suite(model, tok, lens_mx, seq_len=seq_len, label=label)
        pub = {
            "wikitext103_bpb": round(float(pub_raw["wikitext103"]["bpb"]), 4),
            "lambada_em": round(float(pub_raw["lambada_openai"]["exact_match_pct"]), 2),
            "arc_easy_acc": round(float(pub_raw["arc_easy"]["acc_pct"]), 2),
            "arc_easy_bnorm": round(float(pub_raw["arc_easy"]["acc_norm_pct"]), 2),
            "sciq_acc": round(float(pub_raw["sciq"]["acc_pct"]), 2),
            "winogrande_acc": round(float(pub_raw["winogrande"]["acc_pct"]), 2),
            "hellaswag_acc": round(float(pub_raw["hellaswag"]["acc_pct"]), 2),
            "hellaswag_bnorm": round(float(pub_raw["hellaswag"]["acc_norm_pct"]), 2),
            "piqa_acc": round(float(pub_raw["piqa"].get("acc_pct", 0.0)), 2),
        }
        qa5 = round((pub["arc_easy_bnorm"] + pub["sciq_acc"] + pub["winogrande_acc"] + pub["hellaswag_bnorm"] + pub["piqa_acc"]) / 5.0, 2)
        pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
        d = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(model, 4096), tok, pr_8k, n_tokens=256, n_loops=1)
        dec8k = {
            "tok_per_sec": round(float(d["tok_per_sec"]), 1),
            "kv_fp16_kb": round(float(d["kv_fp16_kb"]), 2),
            "prefill_ms": round(float(d["prefill_ms"]), 2),
        }
    if run_demos:
        demo_prompts = {
            "identity_brec_kv": "Why does BReC-DM6L use much less KV cache than a standard Transformer?",
            "truly_unseen_python_merge": "Write a Python function `merge_sorted(a, b)` that merges two sorted lists into a single sorted list.",
            "truly_unseen_python_freq": "Write a Python function `word_counts(text)` that returns a dictionary mapping each lowercase word to its frequency.",
            "unseen_systems_qa": "Explain the difference between a list and a tuple in Python.",
        }
        demos = {k: generate_qa_static(eng32, tok, format_qa_prompt(q), max_new_tokens=160, stop_str=STOP_MARKER) for k, q in demo_prompts.items()}

    return {
        "label": label,
        "params": model.count_parameters()["total"],
        "eval_min": round((time.perf_counter() - t0) / 60.0, 2),
        "internal": {
            "code_2k_full": round(c2k, 4),
            "edu_2k_full": round(e2k, 4),
            "code_8k_512kb": round(c8k, 4),
            "code_16k_512kb": round(c16k, 4),
            "algo_id_1500m": round(100.0 * float(algo["exact_match"]), 2),
        },
        "public": pub,
        "qa5_bn_avg": qa5,
        "untargeted": untargeted,
        "doc_qa_n64": dq64,
        "distractor_needle_n32": dn32,
        "ruler_mk_niah_n32": mk_niah,
        "ruler_vt_2hop_n32": vt_2hop,
        "passkey_v2": pk48,
        "decode_8k": dec8k,
        "demos": demos,
    }


def train_sft_v7(tok: Tokenizer, tr: np.ndarray, vc: np.ndarray, vb_np: np.ndarray, lens_np: np.ndarray, seq_len: int) -> Tuple[Path, Dict[str, Any]]:
    ckpt_path = OUT_DIR / "model.safetensors"
    meta_path = OUT_DIR / "train_meta.json"
    if ckpt_path.exists() and meta_path.exists():
        print(f"[{_ts()}] Reusing trained SFT v7 checkpoint at {ckpt_path}")
        return ckpt_path, json.loads(meta_path.read_text())

    seed = 42
    total_steps = 1200
    peak_lr, adam_lr = 1.5e-4, 9.0e-5
    ssmax_lr = 2.5e-3
    long_every = 7  # ~15% organic 3.5-5.8KB curriculum steps (171 steps)

    np.random.seed(seed)
    mx.random.seed(seed)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    sft_ids, sft_msk, long_ids, long_msk, rep_ids, pool_stats = build_sft_v7_masked_windows(
        tok, tr, seq_len=seq_len, n_short_windows=10000, n_long_windows=600, seed=71001
    )
    print(f"[{_ts()}] [SFT v7 Data] {pool_stats}")

    model, cfg = build_grown_dm6l_v2_50m(
        vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL, use_checkpoint=False
    )
    model.load_weights(str(BASE_91M_CKPT))
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=peak_lr,
        adam_lr=adam_lr,
        total_steps=total_steps,
        warmup_steps=60,
        min_ratio=0.05,
        muon_wd=0.04,
        adam_wd=0.05,
    )
    opt.init(master)

    ssmax_sched = optim.join_schedules(
        [optim.linear_schedule(0.0, ssmax_lr, 60), optim.cosine_decay(ssmax_lr, total_steps - 60, ssmax_lr * 0.1)],
        [60],
    )
    opt_ssmax = optim.Adam(learning_rate=ssmax_sched)
    ssmax_params = {"g2": master["global_2"]["ssmax_s"], "g4": master["global_4"]["ssmax_s"]}
    opt_ssmax.init(ssmax_params)
    mx.eval(opt.state, opt_ssmax.state)

    vg_sft_short = nn.value_and_grad(model, lambda m, x, msk: compute_masked_sft_loss(m, x, msk, use_checkpoint=False))
    vg_sft_long = nn.value_and_grad(model, lambda m, x, msk: compute_masked_sft_loss(m, x, msk, use_checkpoint=True))
    vg_rep = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2])

    rng = np.random.default_rng(seed)
    s_perm = rng.permutation(len(sft_ids))
    l_perm = rng.permutation(len(long_ids))
    r_perm = rng.permutation(len(rep_ids))
    s_ptr = l_ptr = r_ptr = 0

    def _draw(arr, perm, ptr, k):
        out = []
        while k > 0:
            if ptr >= len(perm):
                perm = rng.permutation(len(arr))
                ptr = 0
            take = min(k, len(perm) - ptr)
            out.append(arr[perm[ptr : ptr + take]])
            ptr += take
            k -= take
        return np.concatenate(out, axis=0), perm, ptr

    print(
        f"\n[{_ts()}] === MILESTONE 71B: SFT v7 (Assistant-Only Mask + 15% Organic 6KB Curriculum + "
        f"Dedicated ssmax Adam {ssmax_lr} + 50% Full Replay | {total_steps} steps) ==="
    )
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ssmax_traj = [{"step": 0, "g2": _read_ssmax_means(master)[0], "g4": _read_ssmax_means(master)[1]}]
    live_code64 = 0.0

    for step in range(total_steps):
        use_long = (step > 0) and (step % long_every == 0)
        if use_long:
            xs_np, l_perm, l_ptr_new = _draw(long_ids, l_perm, l_ptr, 2)
            # Reuse exact indices for mask
            idx_l = l_perm[l_ptr : l_ptr + 2] if l_ptr + 2 <= len(l_perm) else np.arange(2)
            ms_np = long_msk[idx_l] if l_ptr + 2 <= len(l_perm) else long_msk[:2]
            l_ptr = l_ptr_new
            # Keep deterministic alignment: draw via indices directly
            xs = mx.array(xs_np.astype(np.int32), dtype=mx.int32)
            ms = mx.array(ms_np.astype(np.uint8), dtype=mx.uint8)
            (ls, ces), g_sft = vg_sft_long(model, xs, ms)
        else:
            if s_ptr + 8 > len(s_perm):
                s_perm = rng.permutation(len(sft_ids))
                s_ptr = 0
            idx_s = s_perm[s_ptr : s_ptr + 8]
            s_ptr += 8
            xs = mx.array(sft_ids[idx_s].astype(np.int32), dtype=mx.int32)
            ms = mx.array(sft_msk[idx_s].astype(np.uint8), dtype=mx.uint8)
            (ls, ces), g_sft = vg_sft_short(model, xs, ms)
        mx.eval(ls, ces, g_sft)

        # Replay batch (8 seqs @ 704 = 50% replay with full NTP + Z-loss + Soft-MTP)
        xr_np, r_perm, r_ptr = _draw(rep_ids, r_perm, r_ptr, 8)
        xr = mx.array(xr_np.astype(np.int32), dtype=mx.int32)
        (lr_l, bpb_r), g_rep = vg_rep(model, xr)
        mx.eval(lr_l, bpb_r, g_rep)

        if not (math.isfinite(float(ces.item())) and math.isfinite(float(bpb_r.item()))):
            raise RuntimeError(f"SFT v7 CIRCUIT-BREAKER at step {step}: non-finite loss")

        # 50/50 gradient blend (clean, zero post-optimizer WD coupling)
        g_tot = tree_map(lambda a, b: 0.5 * a.astype(mx.float32) + 0.5 * b.astype(mx.float32), g_sft, g_rep)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)

        g_ssmax = {"g2": g_tot["global_2"]["ssmax_s"], "g4": g_tot["global_4"]["ssmax_s"]}
        g_main = _zero_ssmax_grads(g_tot)

        master = opt.apply_gradients(g_main, master)
        ssmax_params = opt_ssmax.apply_gradients(g_ssmax, {"g2": master["global_2"]["ssmax_s"], "g4": master["global_4"]["ssmax_s"]})
        master["global_2"]["ssmax_s"] = ssmax_params["g2"]
        master["global_4"]["ssmax_s"] = ssmax_params["g4"]
        model.update(to_bf16(master))
        mx.eval(master, model.state, opt.state, opt_ssmax.state, gnorm)

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            live_code64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
            g2_s, g4_s = _read_ssmax_means(master)
            ssmax_traj.append({"step": step + 1, "g2": g2_s, "g4": g4_s})
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] 91m_sftv7 step={step+1:4d}/{total_steps} | sft_ce={float(ces.item()):.3f} "
                f"rep_bpb={float(bpb_r.item()):.4f} | Code64={live_code64:.4f} | "
                f"ssmax=({g2_s:.3f},{g4_s:.3f}) | gnorm={float(gnorm.item()):.3f} | "
                f"RAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    model.update(master)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    meta = {
        "train_min": train_min,
        "peak_ram_gb": peak_gb,
        "live_code64": round(live_code64, 4),
        "pool_stats": pool_stats,
        "ssmax_traj": ssmax_traj,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    del model, master, opt, opt_nm, opt_ssmax
    gc.collect()
    mx.clear_cache()
    return ckpt_path, meta


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, bpt, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    # 1. Train SFT v7
    ckpt_v7, train_meta = train_sft_v7(tok, tr, vc, vb_np, lens_np, seq_len)

    # 2. Evaluate SFT v7 (Full suite + untargeted + n=64 DocQA + RULER-lite + demos)
    m_v7, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    m_v7.load_weights(str(ckpt_v7))
    m_v7.set_dtype(mx.bfloat16)
    mx.eval(m_v7.parameters())
    reload_c64 = eval_shard_bpb_exact(m_v7, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
    parity_diff = abs(train_meta["live_code64"] - reload_c64)
    print(f"\n[SFT v7 PARITY] live_Code64={train_meta['live_code64']:.4f} vs reloaded={reload_c64:.4f} (diff={parity_diff:.5f})")

    ev_v7 = eval_model_rigorous("91M SFT v7", m_v7, tok, vc, ve, lens_mx, seq_len, run_full_public=True, run_demos=True)
    ev_v7["train_meta"] = train_meta
    ev_v7["parity_diff"] = round(parity_diff, 6)
    ev_v7["engram_wakeup"] = measure_engram_wakeup(ckpt_v7)
    del m_v7
    gc.collect()
    mx.clear_cache()

    # 3. Head-to-Head Rigorous Baselines on identical Untargeted + n=64 + RULER-lite seeds
    baselines: Dict[str, Any] = {}
    v5_hits = sorted(Path("runs").glob("**/44_*sftv5*/model.safetensors"))
    if v5_hits:
        m61, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
        m61.load_weights(str(v5_hits[0]))
        m61.set_dtype(mx.bfloat16)
        mx.eval(m61.parameters())
        baselines["61M_sftv5"] = eval_model_rigorous("61M SFT v5", m61, tok, vc, ve, lens_mx, seq_len, run_full_public=False)
        del m61
        gc.collect()
        mx.clear_cache()

    for key, lbl, ckpt in [
        ("91M_base_m69", "91M Base (M69)", BASE_91M_CKPT),
        ("91M_sftv6", "91M SFT v6", Path("runs/m70_91m_sftv6/model.safetensors")),
    ]:
        if ckpt.exists():
            m91, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
            m91.load_weights(str(ckpt))
            m91.set_dtype(mx.bfloat16)
            mx.eval(m91.parameters())
            baselines[key] = eval_model_rigorous(lbl, m91, tok, vc, ve, lens_mx, seq_len, run_full_public=False)
            del m91
            gc.collect()
            mx.clear_cache()

    # Inject existing M62/M69/M70 public numbers for complete comparison table
    m69_pub = json.loads(Path("runs/m69_scaled_bridge/m69_summary.json").read_text())["m69_scaled_grow_bridge"]["public"]
    m70_pub = json.loads(Path("runs/m70_91m_sftv6/summary.json").read_text())["public"]
    v5_pub = {"wikitext103_bpb": 1.4674, "lambada_em": 11.5, "arc_easy_acc": 37.4, "arc_easy_bnorm": 37.4, "sciq_acc": 68.7, "winogrande_acc": 48.8, "hellaswag_acc": 32.0, "hellaswag_bnorm": 33.6, "piqa_acc": 59.0}
    if "61M_sftv5" in baselines:
        baselines["61M_sftv5"]["public"] = v5_pub
        baselines["61M_sftv5"]["qa5_bn_avg"] = 49.50
    if "91M_base_m69" in baselines:
        baselines["91M_base_m69"]["public"] = m69_pub
        baselines["91M_base_m69"]["qa5_bn_avg"] = 50.31
    if "91M_sftv6" in baselines:
        baselines["91M_sftv6"]["public"] = m70_pub
        baselines["91M_sftv6"]["qa5_bn_avg"] = 49.83

    all_res = {"91M_sftv7": ev_v7, "baselines": baselines}
    (OUT_DIR / "summary.json").write_text(json.dumps(all_res, indent=2))

    # Build Markdown Report
    rows_pub = [
        "| Model | Code 2K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | 5-QA BN | ARC-C (BN) | OBQA (BN) | BoolQ-1k | **Untargeted 3-Avg** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_ret = [
        "| Model | Doc 8K (`n=64`) | Doc 16K (`n=64`, 95% CI) | Doc 32K (`n=64`, 95% CI) | DN 32K (`n=32`) | RULER MK-NIAH 8K / 16K / 32K | RULER VT-2Hop 4K / 8K / 16K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ordered = [
        ("61M SFT v5", baselines.get("61M_sftv5")),
        ("91M Base (M69)", baselines.get("91M_base_m69")),
        ("91M SFT v6", baselines.get("91M_sftv6")),
        ("**91M SFT v7**", ev_v7),
    ]
    for lbl, r in ordered:
        if not r:
            continue
        i, p, u = r["internal"], r["public"], r["untargeted"]
        rows_pub.append(
            f"| {lbl} | `{i['code_2k_full']:.4f}` | `{i['code_16k_512kb']:.4f}` | `{i['edu_2k_full']:.4f}` | "
            f"`{i['algo_id_1500m']:.1f}%` | `{p['wikitext103_bpb']:.4f}` | `{p['lambada_em']:.1f}%` | `{r['qa5_bn_avg']:.2f}%` | "
            f"`{u['arc_challenge']['acc_norm_pct']:.1f}%` | `{u['openbookqa']['acc_norm_pct']:.1f}%` | "
            f"`{u['boolq_1k']['acc_pct']:.1f}%` | **`{u['untargeted_3_avg']:.2f}%`** |"
        )
        dq, dn, mk, vt = r["doc_qa_n64"], r["distractor_needle_n32"], r["ruler_mk_niah_n32"], r["ruler_vt_2hop_n32"]
        rows_ret.append(
            f"| {lbl} | `{dq['8K']['em_pct']:.1f}%` | `{dq['16K']['em_pct']:.1f}%` ({dq['16K']['ci95_lo']}-{dq['16K']['ci95_hi']}) | "
            f"`{dq['32K']['em_pct']:.1f}%` ({dq['32K']['ci95_lo']}-{dq['32K']['ci95_hi']}) | `{dn['32K']['greedy_em_pct']:.1f}%` | "
            f"`{mk['8K']['em_pct']:.1f}%` / `{mk['16K']['em_pct']:.1f}%` / `{mk['32K']['em_pct']:.1f}%` | "
            f"`{vt['4K']['em_pct']:.1f}%` / `{vt['8K']['em_pct']:.1f}%` / `{vt['16K']['em_pct']:.1f}%` |"
        )

    lines = [
        "# Milestone 71B — Clean `SFT v7` (Assistant-Masked + Organic 6 KB Curriculum) & Untargeted/RULER-lite Audit",
        "",
        f"- **Training:** `{train_meta['train_min']} min` | Peak RAM `{train_meta['peak_ram_gb']} GB` | Parity diff `{parity_diff:.5f}`",
        f"- **Organic `ssmax_s` Trajectory:** `{json.dumps(train_meta['ssmax_traj'])}`",
        f"- **Cold 8K Static Decode (`SFT v7`):** `{json.dumps(ev_v7['decode_8k'])}`",
        "",
        "## 1. Retention, Targeted Public Suite, and Untargeted Benchmarks (`ARC-C`, `OBQA`, `BoolQ`)",
        "",
        *rows_pub,
        "",
        "## 2. High-Power Held-Out Retrieval (`n=64` DocQA, `n=32` DN) & Disjoint `RULER-lite`",
        "",
        *rows_ret,
        "",
        "## 3. Unseen Qualitative Transcripts (`91M SFT v7`)",
        "",
    ]
    for k, v in (ev_v7["demos"] or {}).items():
        lines += [f"### `{k}`", v, ""]
    lines += [
        "### `32K_doc_qa_sample`", ev_v7["doc_qa_n64"]["32K"]["sample"], "",
        "### `32K_ruler_mk_niah_sample`", ev_v7["ruler_mk_niah_n32"]["32K"]["sample"], "",
        "### `16K_ruler_vt_2hop_sample`", ev_v7["ruler_vt_2hop_n32"]["16K"]["sample"], "",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "M71B_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
