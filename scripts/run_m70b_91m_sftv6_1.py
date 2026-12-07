"""
Milestone 70B — Flagship BReC-DM6L-v2-91M-Instruct (SFT v6.1, ~19 min):
Exact 1:1 controlled fix for M70's premature-period shortcut at 16K/32K Doc Q&A:
  - Engram-Shielded / Global-Focused 3-Zone SFT Routing (peak_lr=1.8e-4, adam_lr=1.05e-4):
      * engram_g2 / engram_g4:          0.50x (blocks local <digit>->'.' shortcut & shields M69 knowledge)
      * global_2 / global_4 / g_kv:     1.15x (~2.07e-4 — full 32 KB multi-digit copy margin)
      * local backbone & embeddings:    0.85x (~1.53e-4 — locks Code 16K & 99.5% Algo ID)
Writes runs/m70b_91m_sftv6_1/M70B_91M_INSTRUCT_REPORT.md and summary.json.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.eval_v2 import bench_compiled_decode_v2, eval_algo_v2, eval_passkey_v2
from brec.posttrain_v3 import MixedPosttrainLoader, eval_distractor_needle_v3
from brec.posttrain_v4_qa import STOP_MARKER, eval_doc_qa_long_context, format_qa_prompt, generate_qa_static
from brec.public_eval import run_public_benchmark_suite
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import ALGO_CLEAN_1500M, eval_shard_bpb_exact
from scripts.run_m67_active_bridge_shootout import GROW_D_TOTAL, measure_engram_wakeup
from scripts.run_m70_91m_sftv6 import BASE_91M_CKPT, M69_SUM, build_sft_v6_qa_windows

OUT_DIR = Path("runs/m70b_91m_sftv6_1")
M70A_SUM = Path("runs/m70_91m_sftv6/summary.json")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _scale_3zone_sft_step(
    old_tree: Any,
    upd_tree: Any,
    engram_scale: float,
    global_scale: float,
    local_scale: float,
    prefix: str = "",
) -> Tuple[Any, int, int, int]:
    if isinstance(upd_tree, dict):
        out = {}
        ne = ng = nl = 0
        for k in upd_tree:
            p = f"{prefix}.{k}" if prefix else str(k)
            if k in old_tree:
                out[k], e, g, l = _scale_3zone_sft_step(old_tree[k], upd_tree[k], engram_scale, global_scale, local_scale, p)
                ne += e; ng += g; nl += l
            else:
                out[k] = upd_tree[k]
        return out, ne, ng, nl
    if isinstance(upd_tree, list):
        out_l = []
        ne = ng = nl = 0
        for i, (a, b) in enumerate(zip(old_tree, upd_tree)):
            p = f"{prefix}.{i}" if prefix else str(i)
            v, e, g, l = _scale_3zone_sft_step(a, b, engram_scale, global_scale, local_scale, p)
            out_l.append(v)
            ne += e; ng += g; nl += l
        return out_l, ne, ng, nl

    if ("engram_g2" in prefix) or ("engram_g4" in prefix):
        return old_tree + engram_scale * (upd_tree - old_tree), 1, 0, 0
    if ("global_2" in prefix) or ("global_4" in prefix) or ("global_kv" in prefix) or ("g_kv" in prefix) or ("glb_" in prefix):
        return old_tree + global_scale * (upd_tree - old_tree), 0, 1, 0
    return old_tree + local_scale * (upd_tree - old_tree), 0, 0, 1


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sum_path = OUT_DIR / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP M70B SFT v6.1 (already finished: {sum_path})")
        return

    seed = 42
    total_steps = 1200
    micro_b, grad_accum = 8, 2
    engram_scale, global_scale, local_scale = 0.50, 1.15, 0.85
    peak_lr, adam_lr = 1.8e-4, 1.05e-4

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

    print(
        f"\n[{_ts()}] === MILESTONE 70B: BReC-DM6L-v2-91M SFT v6.1 "
        f"(Engram-Shielded={engram_scale}x | Global={global_scale}x | Local={local_scale}x | LR={peak_lr}/{adam_lr}) ==="
    )
    sft_w, rep_w, pool_stats = build_sft_v6_qa_windows(tok, tr, seq_len=seq_len, n_sft_windows=12000, seed=70001)
    print(f"  [SFT v6.1 Data] {pool_stats}")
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
                raise RuntimeError(f"SFT v6.1 CIRCUIT-BREAKER at step {step}: non-finite bpb={bv}")
            bytes_seen += bm
            bpb_s += bv
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)

        grads = tree_map(lambda g: g * inv_accum, acc_g)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        upd_master = opt.apply_gradients(grads, master_params)
        master_params, ne, ng, nl = _scale_3zone_sft_step(master_params, upd_master, engram_scale, global_scale, local_scale)
        if not logged_routing:
            print(
                f"  [{_ts()}] 3-Zone SFT Routing verified: engram={ne} ({engram_scale}x) | "
                f"global={ng} ({global_scale}x) | local/other={nl} ({local_scale}x)"
            )
            logged_routing = True
        model.update(to_bf16(master_params))
        lr = opt_nm.learning_rate
        mx.eval(master_params, model.state, opt.state, gn, lr)
        gn_v = float(gn.item())
        if not math.isfinite(gn_v):
            raise RuntimeError(f"SFT v6.1 CIRCUIT-BREAKER at step {step}: non-finite gnorm={gn_v}")

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            live_code64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
            ca = float(model.effective_char_alpha().item())
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] 91m_sftv6.1 step={step+1:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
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

    reloaded, _ = build_grown_dm6l_v2_50m(
        vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL, use_checkpoint=False
    )
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    reloaded_code64 = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
    parity_diff = abs(live_code64 - reloaded_code64)
    print(f"\n[SFT v6.1 PARITY] live_Code64={live_code64:.4f} vs reloaded_Code64={reloaded_code64:.4f} (diff={parity_diff:.5f})")

    print(f"\n[{_ts()}] === EVALUATING BReC-DM6L-v2-91M-Instruct (SFT v6.1) ===")
    c2k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    e2k = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    c8k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=2400, max_seqs=64, batch_size=2)
    c16k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=4800, max_seqs=32, batch_size=1)
    algo = eval_algo_v2(reloaded, tok, ALGO_CLEAN_1500M, max_samples=200)

    eng32 = build_dm6l_v2_50m_engine(reloaded, global_cap=13312)
    pk48 = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng32, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    dn = eval_distractor_needle_v3(eng32, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=16)
    dq = eval_doc_qa_long_context(eng32, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=16, seed=51999)
    for tag in ("1K", "4K", "8K", "16K", "32K"):
        print(f"  [Zero-Shot {tag:3s}] DistractorNeedle={dn[tag]['greedy_em_pct']:5.1f}% | NaturalDocQA={dq[tag]['em_pct']:5.1f}%")

    demo_prompts = {
        "identity_brec_kv": "Why does BReC-DM6L use much less KV cache than a standard Transformer?",
        "truly_unseen_python_merge": "Write a Python function `merge_sorted(a, b)` that merges two sorted lists into a single sorted list.",
        "truly_unseen_python_freq": "Write a Python function `word_counts(text)` that returns a dictionary mapping each lowercase word to its frequency.",
        "unseen_systems_qa": "Explain the difference between a list and a tuple in Python.",
    }
    demos = {k: generate_qa_static(eng32, tok, format_qa_prompt(q), max_new_tokens=160, stop_str=STOP_MARKER) for k, q in demo_prompts.items()}

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    dec8k = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(reloaded, 4096), tok, pr_8k, n_tokens=256, n_loops=1)

    pub_raw = run_public_benchmark_suite(reloaded, tok, lens_mx, seq_len=seq_len, label="BReC-DM6L-v2-91M-Instruct (SFT v6.1)")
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
        "label": "BReC-DM6L-v2-91M-Instruct (SFT v6.1)",
        "params": reloaded.count_parameters()["total"],
        "train_min": train_min,
        "peak_ram_gb": peak_gb,
        "parity_diff": round(parity_diff, 6),
        "routing": {"engram": engram_scale, "global": global_scale, "local": local_scale, "peak_lr": peak_lr, "adam_lr": adam_lr},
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

    m69 = json.loads(M69_SUM.read_text())["m69_scaled_grow_bridge"]
    v6a = json.loads(M70A_SUM.read_text())
    m69_p, v6a_p = m69["public"], v6a["public"]
    m69_qa5 = (m69_p["arc_easy_bnorm"] + m69_p["sciq_acc"] + m69_p["winogrande_acc"] + m69_p["hellaswag_bnorm"] + m69_p["piqa_acc"]) / 5.0

    lines = [
        "# Milestone 70B — Flagship `BReC-DM6L-v2-91M-Instruct` (`SFT v6.1`: Engram-Shielded / Global-Focused)",
        "",
        "## 1. External Public Benchmarks & Retention",
        "",
        "| Model | Params | Code 2K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| `v2-50M Base (v0.18)` | `61.02M` | `0.6086` | `0.3961` | `1.1730` | `99.5%` | `1.4397` | `11.7%` | `37.8%` (`37.0%`) | `68.3%` | `49.8%` | `31.6%` (`34.7%`) | `58.1%` | **`49.58%`** |",
        "| `v2-50M Instruct (SFT v5)` | `61.02M` | `0.6369` | `0.4750` | `1.1999` | `99.0%` | `1.4674` | `11.5%` | `37.4%` (`37.4%`) | `68.7%` | `48.8%` | `32.0%` (`33.6%`) | `59.0%` | **`49.50%`** |",
        f"| `v2-91M Base (M69 v0.20)` | `91.06M` | `{m69['internal']['code_2k_full']:.4f}` | `{m69['internal']['code_16k_512kb']:.4f}` | `{m69['internal']['edu_2k_full']:.4f}` | `{m69['internal']['algo_id_1500m']:.1f}%` | `{m69_p['wikitext103_bpb']:.4f}` | `{m69_p['lambada_em']:.1f}%` | `{m69_p['arc_easy_acc']:.1f}%` (`{m69_p['arc_easy_bnorm']:.1f}%`) | `{m69_p['sciq_acc']:.1f}%` | `{m69_p['winogrande_acc']:.1f}%` | `{m69_p['hellaswag_acc']:.1f}%` (`{m69_p['hellaswag_bnorm']:.1f}%`) | `{m69_p['piqa_acc']:.1f}%` | **`{m69_qa5:.2f}%`** |",
        f"| `v2-91M Instruct (SFT v6)` | `91.06M` | `{v6a['internal']['code_2k_full']:.4f}` | `{v6a['internal']['code_16k_512kb']:.4f}` | `{v6a['internal']['edu_2k_full']:.4f}` | `{v6a['internal']['algo_id_1500m']:.1f}%` | `{v6a_p['wikitext103_bpb']:.4f}` | `{v6a_p['lambada_em']:.1f}%` | `{v6a_p['arc_easy_acc']:.1f}%` (`{v6a_p['arc_easy_bnorm']:.1f}%`) | `{v6a_p['sciq_acc']:.1f}%` | `{v6a_p['winogrande_acc']:.1f}%` | `{v6a_p['hellaswag_acc']:.1f}%` (`{v6a_p['hellaswag_bnorm']:.1f}%`) | `{v6a_p['piqa_acc']:.1f}%` | **`{v6a['qa5_bn_avg']:.2f}%`** |",
        f"| **`v2-91M Instruct (SFT v6.1)`** | **`91.06M`** | **`{c2k:.4f}`** | **`{c16k:.4f}`** | **`{e2k:.4f}`** | **`{res['internal']['algo_id_1500m']:.1f}%`** | **`{pub['wikitext103_bpb']:.4f}`** | **`{pub['lambada_em']:.1f}%`** | **`{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`)** | **`{pub['sciq_acc']:.1f}%`** | **`{pub['winogrande_acc']:.1f}%`** | **`{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`)** | **`{pub['piqa_acc']:.1f}%`** | **`{qa5:.2f}%`** |",
        "",
        "## 2. Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval (`v6.1` vs `v6` vs `v5`)",
        f"- **Cold 8K Static Decode:** `{res['decode_8k']['tok_per_sec']} tok/s` | **8K KV:** `{res['decode_8k']['kv_fp16_kb']} KB` | **Prefill:** `{res['decode_8k']['prefill_ms']} ms`",
        "",
        "| Context | Multiple | Passkey48 EM | Distractor Needle (`v6.1` / `v6` / `v5`) | Natural Doc Q&A (`v6.1` / `v6` / `v5`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    v5_dn = {"1K": 100.0, "4K": 100.0, "8K": 100.0, "16K": 100.0, "32K": 100.0}
    v5_dq = {"1K": 100.0, "4K": 100.0, "8K": 100.0, "16K": 93.8, "32K": 81.2}
    for tag, mult in [("1K", "0.5×"), ("4K", "2×"), ("8K", "4×"), ("16K", "8×"), ("32K", "16×")]:
        pk_s = f"**{pk48[tag]['greedy_em_pct']:.1f}%**" if tag in pk48 else "—"
        lines.append(
            f"| **{tag}** | {mult} | {pk_s} | "
            f"**{dn[tag]['greedy_em_pct']:.1f}%** / {v6a['distractor_needle_1k_to_32k'][tag]['greedy_em_pct']:.1f}% / {v5_dn[tag]:.1f}% | "
            f"**{dq[tag]['em_pct']:.1f}%** / {v6a['doc_qa_1k_to_32k'][tag]['em_pct']:.1f}% / {v5_dq[tag]:.1f}% |"
        )
    lines += ["", "## 3. Qualitative Unseen Transcripts (`BReC-DM6L-v2-91M-Instruct` SFT v6.1)", ""]
    for k, v in demos.items():
        lines += [f"### `{k}`", v, ""]
    lines += ["### `32K_doc_qa_sample`", dq["32K"]["sample"], ""]

    report = "\n".join(lines) + "\n"
    (OUT_DIR / "M70B_91M_INSTRUCT_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
