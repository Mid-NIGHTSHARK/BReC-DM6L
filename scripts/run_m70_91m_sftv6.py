"""
Milestone 70 — Flagship BReC-DM6L-v2-91M-Instruct (SFT v6, ~22 min GPU):
Starts from locked v0.20.0 base (runs/m69_scaled_bridge/m69_scaled_grow_bridge/model.safetensors, 91.06M):
  - Exact 1,200-step (micro_b=8, grad_accum=2), 50% mix_1500mb replay, 60% <=1.65KB retrieval budget as SFT v5
  - Upgrade 1: Engram-Boosted SFT Step Routing (engram=2.2x, core=0.65x, LR=1.6e-4/9.5e-5) to slash WT-103/QA drift
  - Upgrade 2: Function-filtered Python coding pool (requires clean def...return, zero URLs/boilerplate)
  - Full 1K -> 32K zero-shot retrieval (Passkey48, Distractor Needle, Natural Doc Q&A), retention (Code 2K/8K/16K,
    Edu 2K, 0-Leak 1500M Algo ID), 7 external HF public benchmarks, cold 8K decode, and unseen transcripts.
Writes runs/m70_91m_sftv6/M70_91M_INSTRUCT_REPORT.md and runs/m70_91m_sftv6/m70_summary.json.
"""
from __future__ import annotations

import gc
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.eval_v2 import bench_compiled_decode_v2, eval_algo_v2, eval_passkey_v2
from brec.posttrain_v3 import MixedPosttrainLoader, eval_distractor_needle_v3, gen_kv_retrieval_example
from brec.posttrain_v4_qa import (
    STOP_MARKER,
    _BUILTIN_SYSTEMS_QA,
    eval_doc_qa_long_context,
    format_qa_prompt,
    format_qa_turn,
    gen_train_doc_qa_example,
    generate_qa_static,
)
from brec.public_eval import run_public_benchmark_suite
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import ALGO_CLEAN_1500M, eval_shard_bpb_exact
from scripts.run_m67_active_bridge_shootout import GROW_D_TOTAL, measure_engram_wakeup

BASE_91M_CKPT = Path("runs/m69_scaled_bridge/m69_scaled_grow_bridge/model.safetensors")
M69_SUM = Path("runs/m69_scaled_bridge/m69_summary.json")
M62_SUM = Path("runs/m25_overnight/m62_summary.json")
OUT_DIR = Path("runs/m70_91m_sftv6")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _load_clean_sft_v6_pools(max_py: int = 3500, max_gen: int = 2500) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    py_pool: List[Tuple[str, str]] = []
    gen_pool: List[Tuple[str, str]] = []

    try:
        ds_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        for row in ds_py:
            inst = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not inst or not out:
                continue
            # Require real Python function implementation (eliminates print-only / snippet noise)
            if "def " not in out or "return" not in out or "http" in out.lower():
                continue
            u = f"{inst}\n{inp}".strip() if inp else inst
            if 20 <= len(u) <= 420 and 35 <= len(out) <= 780:
                if "```" not in out:
                    out = f"```python\n{out}\n```"
                py_pool.append((u, out))
                if len(py_pool) >= max_py:
                    break
    except Exception as e:
        print(f"  [WARN] python_code_instructions load failed: {e}")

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
    except Exception as e:
        print(f"  [WARN] alpaca-cleaned load failed: {e}")

    return py_pool, gen_pool


def build_sft_v6_qa_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_sft_windows: int = 12000,
    seed: int = 70001,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    rng = random.Random(seed)
    py_pool, gen_pool = _load_clean_sft_v6_pools()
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
        if u < 0.30:
            _push(gen_train_doc_qa_example(rng, max_bytes=1650))
        elif u < 0.60:
            _push(gen_kv_retrieval_example(rng, max_bytes=1650))
        elif u < 0.85:
            if py_pool and rng.random() < 0.94:
                q, a = rng.choice(py_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))
        else:
            if gen_pool and rng.random() < 0.90:
                q, a = rng.choice(gen_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))

    sft_arr = np.asarray(packed[:n_sft_windows], dtype=np.uint16)
    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_sft_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 70)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_arr = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_arr[i] = replay_tokens[off : off + seq_len]

    stats = {"py_pool_size": len(py_pool), "gen_pool_size": len(gen_pool), "sft_windows": len(sft_arr)}
    return sft_arr, rep_arr, stats


def _scale_sft_step(
    old_tree: Any,
    upd_tree: Any,
    engram_scale: float,
    core_scale: float,
    prefix: str = "",
) -> Tuple[Any, int, int]:
    if isinstance(upd_tree, dict):
        out = {}
        ne_tot = nc_tot = 0
        for k in upd_tree:
            p = f"{prefix}.{k}" if prefix else str(k)
            if k in old_tree:
                out[k], ne, nc = _scale_sft_step(old_tree[k], upd_tree[k], engram_scale, core_scale, p)
                ne_tot += ne
                nc_tot += nc
            else:
                out[k] = upd_tree[k]
        return out, ne_tot, nc_tot
    if isinstance(upd_tree, list):
        out_l = []
        ne_tot = nc_tot = 0
        for i, (a, b) in enumerate(zip(old_tree, upd_tree)):
            p = f"{prefix}.{i}" if prefix else str(i)
            v, ne, nc = _scale_sft_step(a, b, engram_scale, core_scale, p)
            out_l.append(v)
            ne_tot += ne
            nc_tot += nc
        return out_l, ne_tot, nc_tot
    is_eng = ("engram_g2" in prefix) or ("engram_g4" in prefix)
    sc = engram_scale if is_eng else core_scale
    return old_tree + sc * (upd_tree - old_tree), (1 if is_eng else 0), (0 if is_eng else 1)


def _call_passkey_compat(model, tok, lens_mx, contexts: Tuple[int, ...], n_trials: int, engine=None) -> Dict[str, Any]:
    return eval_passkey_v2(
        model, tok, lens_mx, engine=engine, contexts_bytes=contexts, n_trials=n_trials, n_loops=1
    )


def _call_needle_compat(model, engine, tok, lens_mx, contexts: Tuple[int, ...], n_trials: int) -> Dict[str, Any]:
    return eval_distractor_needle_v3(engine, tok, contexts_bytes=contexts, n_trials=n_trials)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = OUT_DIR / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP M70 SFT v6 (already finished: {sum_path})")
        return

    seed = 42
    total_steps = 1200
    micro_b, grad_accum = 8, 2
    engram_scale, core_scale = 2.2, 0.65
    peak_lr, adam_lr = 1.6e-4, 9.5e-5

    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    print(f"[{_ts()}] Loading v0.20.0 base ({BASE_91M_CKPT}) into 91.06M Engram-Grow...")
    model, cfg = build_grown_dm6l_v2_50m(
        vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL, use_checkpoint=False
    )
    model.load_weights(str(BASE_91M_CKPT))
    master_params = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(master_params, model.parameters())

    # 2-second eval preflight BEFORE training so post-training eval can never crash on a signature mismatch
    print(f"[{_ts()}] Running 2-second 1-trial eval preflight...")
    eng_pre = build_dm6l_v2_50m_engine(model, global_cap=2048)
    pk_chk = _call_passkey_compat(model, tok, lens_mx, contexts=(1024,), n_trials=1, engine=eng_pre)
    dn_chk = _call_needle_compat(model, eng_pre, tok, lens_mx, contexts=(1024,), n_trials=1)
    assert "greedy_em_pct" in pk_chk["1K"] and "greedy_em_pct" in dn_chk["1K"]
    _ = eval_doc_qa_long_context(eng_pre, tok, contexts_bytes=(1024,), n_trials=1, seed=70999)
    del eng_pre
    gc.collect()
    mx.clear_cache()
    print(f"  [{_ts()}] Preflight OK (Passkey48, DistractorNeedle, DocQA all verified on 91.06M).")

    print(
        f"\n[{_ts()}] === MILESTONE 70: BReC-DM6L-v2-91M SFT v6 "
        f"(60% <=1.65KB Retrieval + 40% Clean-Def Python/Chat + 50% Replay | {total_steps} steps | "
        f"eng={engram_scale}x core={core_scale}x) ==="
    )
    sft_w, rep_w, pool_stats = build_sft_v6_qa_windows(tok, tr, seq_len=seq_len, n_sft_windows=12000, seed=70001)
    print(f"  [SFT v6 Data] {pool_stats}")
    loader = MixedPosttrainLoader(sft_w, rep_w, lens_np, replay_frac=0.50, seed=seed)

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
    opt.init(master_params)
    mx.eval(opt.state)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2])

    def micro_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    logged_routing = False
    live_code64 = 0.0

    for step in range(total_steps):
        acc_g = None
        bpb_s = 0.0
        for _ in range(grad_accum):
            xb, bm = loader.next_batch(micro_b)
            lm, bpm, gm = c_grad(xb)
            mx.eval(lm, bpm, gm)
            bv = float(bpm.item())
            if not math.isfinite(bv):
                raise RuntimeError(f"SFT v6 CIRCUIT-BREAKER at step {step}: non-finite bpb={bv}")
            bytes_seen += bm
            bpb_s += bv
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)

        grads = tree_map(lambda g: g * inv_accum, acc_g)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        upd_master = opt.apply_gradients(grads, master_params)
        master_params, ne, nc = _scale_sft_step(master_params, upd_master, engram_scale, core_scale)
        if not logged_routing:
            print(f"  [{_ts()}] SFT v6 step routing verified: engram_leaves={ne} ({engram_scale}x) | core_leaves={nc} ({core_scale}x)")
            logged_routing = True
        model.update(to_bf16(master_params))
        lr = opt_nm.learning_rate
        mx.eval(master_params, model.state, opt.state, gn, lr)
        gn_v = float(gn.item())
        if not math.isfinite(gn_v):
            raise RuntimeError(f"SFT v6 CIRCUIT-BREAKER at step {step}: non-finite gnorm={gn_v}")

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            live_code64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
            ca = float(model.effective_char_alpha().item())
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] 91m_sftv6 step={step+1:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(lr.item()):.5f} | tr_bpb={bpb_s/grad_accum:.4f} | Code64={live_code64:.4f} | "
                f"ca={ca:.3f} | gnorm={gn_v:.3f} | RAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    ckpt_path = OUT_DIR / "model.safetensors"
    model.update(master_params)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    del model, master_params, opt, opt_nm, c_grad
    gc.collect()
    mx.clear_cache()

    # Reload fresh for exact parity check + full evaluation
    reloaded, _ = build_grown_dm6l_v2_50m(
        vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL, use_checkpoint=False
    )
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    reloaded_code64 = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
    parity_diff = abs(live_code64 - reloaded_code64)
    print(f"\n[SFT v6 PARITY] live_Code64={live_code64:.4f} vs reloaded_Code64={reloaded_code64:.4f} (diff={parity_diff:.5f})")

    print(f"\n[{_ts()}] === EVALUATING BReC-DM6L-v2-91M-Instruct (1K -> 32K RETRIEVAL + RETENTION + PUBLIC SUITE) ===")
    c2k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    e2k = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    c8k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=2400, max_seqs=64, batch_size=2)
    c16k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=4800, max_seqs=32, batch_size=1)
    algo = eval_algo_v2(reloaded, tok, ALGO_CLEAN_1500M, max_samples=200)

    eng32 = build_dm6l_v2_50m_engine(reloaded, global_cap=13312)
    pk48 = _call_passkey_compat(reloaded, tok, lens_mx, contexts=(1024, 4096, 8192), n_trials=48, engine=eng32)
    dn = _call_needle_compat(reloaded, eng32, tok, lens_mx, contexts=(1024, 4096, 8192, 16384, 32768), n_trials=16)
    dq = eval_doc_qa_long_context(eng32, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=16, seed=51999)
    for tag in ("1K", "4K", "8K", "16K", "32K"):
        print(f"  [Zero-Shot {tag:3s}] DistractorNeedle={dn[tag]['greedy_em_pct']:5.1f}% | NaturalDocQA={dq[tag]['em_pct']:5.1f}%")

    # Qualitative truly unseen transcripts (exact M62 prompts + systems QA)
    demo_prompts = {
        "identity_brec_kv": "Why does BReC-DM6L use much less KV cache than a standard Transformer?",
        "truly_unseen_python_merge": "Write a Python function `merge_sorted(a, b)` that merges two sorted lists into a single sorted list.",
        "truly_unseen_python_freq": "Write a Python function `word_counts(text)` that returns a dictionary mapping each lowercase word to its frequency.",
        "unseen_systems_qa": "Explain the difference between a list and a tuple in Python.",
    }
    demos = {k: generate_qa_static(eng32, tok, format_qa_prompt(q), max_new_tokens=160, stop_str=STOP_MARKER) for k, q in demo_prompts.items()}

    # Cold 8K decode benchmark
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    dec8k = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(reloaded, 4096), tok, pr_8k, n_tokens=256, n_loops=1)

    # Full 7-benchmark Public Suite
    pub_raw = run_public_benchmark_suite(reloaded, tok, lens_mx, seq_len=seq_len, label="BReC-DM6L-v2-91M-Instruct (SFT v6)")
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
    qa5 = (pub["arc_easy_bnorm"] + pub["sciq_acc"] + pub["winogrande_acc"] + pub["hellaswag_bnorm"] + pub["piqa_acc"]) / 5.0
    wakeup = measure_engram_wakeup(ckpt_path)

    res = {
        "label": "BReC-DM6L-v2-91M-Instruct (SFT v6)",
        "params": reloaded.count_parameters()["total"],
        "train_min": train_min,
        "peak_ram_gb": peak_gb,
        "parity_diff": round(parity_diff, 6),
        "pool_stats": pool_stats,
        "engram_wakeup": wakeup,
        "decode_8k": {
            "tok_per_sec": round(float(dec8k["tok_per_sec"]), 1),
            "kv_fp16_kb": round(float(dec8k["kv_fp16_kb"]), 2),
            "prefill_ms": round(float(dec8k["prefill_ms"]), 2),
        },
        "internal": {
            "code_2k_full": round(c2k, 4),
            "edu_2k_full": round(e2k, 4),
            "code_8k_512kb": round(c8k, 4),
            "code_16k_512kb": round(c16k, 4),
            "algo_id_1500m": round(100.0 * float(algo["exact_match"]), 2),
        },
        "public": pub,
        "qa5_bn_avg": round(qa5, 2),
        "passkey_v2": pk48,
        "distractor_needle_1k_to_32k": dn,
        "doc_qa_1k_to_32k": dq,
        "demos": demos,
    }
    sum_path.write_text(json.dumps(res, indent=2))

    # Build side-by-side M70 Report against v2-50M Base, v2-50M Instruct (SFT v5), and v2-91M Base (M69)
    m69 = json.loads(M69_SUM.read_text())["m69_scaled_grow_bridge"]
    v5_pub = {"wikitext103_bpb": 1.4674, "lambada_em": 11.5, "arc_easy_acc": 37.4, "arc_easy_bnorm": 37.4, "sciq_acc": 68.7, "winogrande_acc": 48.8, "hellaswag_acc": 32.0, "hellaswag_bnorm": 33.6, "piqa_acc": 59.0}
    v5_qa5 = (37.4 + 68.7 + 48.8 + 33.6 + 59.0) / 5.0
    m69_p = m69["public"]
    m69_qa5 = (m69_p["arc_easy_bnorm"] + m69_p["sciq_acc"] + m69_p["winogrande_acc"] + m69_p["hellaswag_bnorm"] + m69_p["piqa_acc"]) / 5.0

    lines = [
        "# Milestone 70 — Flagship `BReC-DM6L-v2-91M-Instruct` (`SFT v6`)",
        "",
        "## 1. External Public Benchmarks & Retention (`91M SFT v6` vs `61M SFT v5` & `91M Base`)",
        "",
        "| Model | Params | Code 2K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| `v2-50M Base (v0.18)` | `61.02M` | `0.6086` | `0.3961` | `1.1730` | `99.5%` | `1.4397` | `11.7%` | `37.8%` (`37.0%`) | `68.3%` | `49.8%` | `31.6%` (`34.7%`) | `58.1%` | **`49.58%`** |",
        f"| `v2-50M Instruct (SFT v5)` | `61.02M` | `0.6369` | `0.4750` | `1.1999` | `99.0%` | `1.4674` | `11.5%` | `37.4%` (`37.4%`) | `68.7%` | `48.8%` | `32.0%` (`33.6%`) | `59.0%` | **`49.50%`** |",
        f"| `v2-91M Base (M69 v0.20)` | `91.06M` | `{m69['internal']['code_2k_full']:.4f}` | `{m69['internal']['code_16k_512kb']:.4f}` | `{m69['internal']['edu_2k_full']:.4f}` | `{m69['internal']['algo_id_1500m']:.1f}%` | `{m69_p['wikitext103_bpb']:.4f}` | `{m69_p['lambada_em']:.1f}%` | `{m69_p['arc_easy_acc']:.1f}%` (`{m69_p['arc_easy_bnorm']:.1f}%`) | `{m69_p['sciq_acc']:.1f}%` | `{m69_p['winogrande_acc']:.1f}%` | `{m69_p['hellaswag_acc']:.1f}%` (`{m69_p['hellaswag_bnorm']:.1f}%`) | `{m69_p['piqa_acc']:.1f}%` | **`{m69_qa5:.2f}%`** |",
        f"| **`v2-91M Instruct (SFT v6)`** | **`91.06M`** | **`{c2k:.4f}`** | **`{c16k:.4f}`** | **`{e2k:.4f}`** | **`{res['internal']['algo_id_1500m']:.1f}%`** | **`{pub['wikitext103_bpb']:.4f}`** | **`{pub['lambada_em']:.1f}%`** | **`{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`)** | **`{pub['sciq_acc']:.1f}%`** | **`{pub['winogrande_acc']:.1f}%`** | **`{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`)** | **`{pub['piqa_acc']:.1f}%`** | **`{qa5:.2f}%`** |",
        "",
        "## 2. Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval (`91M SFT v6` vs `61M SFT v5`)",
        f"- **Cold 8K Static Decode:** `{res['decode_8k']['tok_per_sec']} tok/s` | **8K KV:** `{res['decode_8k']['kv_fp16_kb']} KB` | **Prefill:** `{res['decode_8k']['prefill_ms']} ms`",
        f"- **Engram Wake-Up:** `{json.dumps(wakeup)}`",
        "",
        "| Context | Multiple | Passkey48 EM | Distractor Needle (`v6` vs `v5`) | Natural Doc Q&A (`v6` vs `v5`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    v5_dn = {"1K": 100.0, "4K": 100.0, "8K": 100.0, "16K": 100.0, "32K": 100.0}
    v5_dq = {"1K": 100.0, "4K": 100.0, "8K": 100.0, "16K": 93.8, "32K": 81.2}
    for tag, mult in [("1K", "0.5×"), ("4K", "2×"), ("8K", "4×"), ("16K", "8×"), ("32K", "16×")]:
        pk_s = f"**{pk48[tag]['greedy_em_pct']:.1f}%**" if tag in pk48 else "—"
        lines.append(
            f"| **{tag}** | {mult} | {pk_s} | **{dn[tag]['greedy_em_pct']:.1f}%** (v5: {v5_dn[tag]:.1f}%) | "
            f"**{dq[tag]['em_pct']:.1f}%** (v5: {v5_dq[tag]:.1f}%) |"
        )
    lines += ["", "## 3. Qualitative Unseen Transcripts (`BReC-DM6L-v2-91M-Instruct`)", ""]
    for k, v in demos.items():
        lines += [f"### `{k}`", v, ""]
    lines += ["### `32K_doc_qa_sample`", dq["32K"]["sample"], ""]

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "M70_91M_INSTRUCT_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
