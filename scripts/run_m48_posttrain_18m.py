"""
Milestone 48 — 18M Head-to-Head WSD-Anneal + SFT v3 Capability Showdown (~25 min total GPU).
Applies the EXACT same 1,500-step (~49 MB, <= 2 KB seq_len=736) post-training stage to BOTH saved 18M checkpoints:
  1. BReC-DM6L-18M-SFTv3 (from 22_brec_dm6l_18m_500m)
  2. B0-Standard-18M-SFTv3 (from 23_b0_standard_18m_500m)
Proves (strictly zero-shot beyond training length & prompt templates):
  - Zero-shot 1K / 4K / 8K Passkey Retrieval EM% (passkey_v2 + hard mid-document distractor needle)
  - OOD 6-9 hop MOD_COT / TRACE_COT & OOD 6-8 digit RADD (LSB-first carry) / ADD_COT
  - Zero catastrophic forgetting on full-shard Code 2K, Matched 512 KB Code 8K, and Edu 2K
  - Unseen Python & technical Q&A qualitative chat generations
Writes runs/m25_overnight/M48_18M_CAPABILITIES.md.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l_18m import build_dm6l_18m_engine, build_dm6l_18m_model
from brec.eval_v2 import (
    StaticDenseB0Engine,
    _eval_shard_bpb,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
)
from brec.pareto_m12 import DenseB0MuonRef
from brec.posttrain_v3 import (
    MixedPosttrainLoader,
    build_posttrain_v3_windows,
    eval_cot_ood_suite_v3,
    eval_distractor_needle_v3,
    generate_text_static,
)
from scripts.run_m47_dm6l_18m_500m import build_zero_leak_500m_algo_id, load_500mb_mc8k_data
from scripts.run_m47b_b0_18m_500m import make_b0_18m_config


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_sft_v3_job(
    job_key: str,
    label: str,
    base_ckpt: Path,
    out_dir: Path,
    tok,
    sft_win: np.ndarray,
    rep_win: np.ndarray,
    ve: np.ndarray,
    vc: np.ndarray,
    vb_np: np.ndarray,
    lens_np: np.ndarray,
    train_seq_len: int,
    clean_algo_path: Path,
    dir_250: Path,
    total_steps: int = 1500,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_key} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    is_dm6l = (job_key == "brec_dm6l_18m_sftv3")
    if is_dm6l:
        model, cfg = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)
    else:
        cfg = make_b0_18m_config(vocab_size=tok.get_vocab_size(), seq_len=max(4096, train_seq_len * 4))
        model = DenseB0MuonRef(cfg)

    model.load_weights(str(base_ckpt))
    master_params = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(master_params, model.parameters())

    micro_b = 8
    grad_accum = 2
    warmup = max(50, int(0.05 * total_steps))
    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=4.0e-4, adam_lr=2.5e-4,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.04, adam_wd=0.05,
    )
    opt.init(master_params)
    mx.eval(opt.state)

    loader = MixedPosttrainLoader(sft_win, rep_win, lens_np, replay_frac=0.45, seed=seed)
    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x: (
            m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2]
            if is_dm6l else m.compute_loss(x, lens_mx, include_mtp=True)[:2]
        ),
    )
    def micro_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads
    def apply_fp32_master(master_p, raw_grads_fp32):
        grads = tree_map(lambda g: g * inv_accum, raw_grads_fp32)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        new_master = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(new_master))
        return new_master, gnorm, opt_nm.learning_rate

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_fp32_master, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    print(f"\n[{_ts()}] === START {job_key} ({label}) from {base_ckpt.name} | steps={total_steps} (45% replay + 55% SFT v3 <=2KB) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        acc_grads = None
        bpb_sum = 0.0
        for _ in range(grad_accum):
            x_mb, b_mb = loader.next_batch(micro_b)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            c64 = _eval_shard_bpb(model, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
            print(
                f"  [{_ts()}] {job_key} step={step:4d}/{total_steps} | {bytes_seen/1e6:4.1f} MB | lr={float(cur_lr.item()):.5f} | "
                f"tr_bpb={bpb_sum/grad_accum:.4f} | Code64={c64:.4f} | RAM={mx.get_peak_memory()/1024**3:.2f} GB | {bytes_seen/dt:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    live_c64 = _eval_shard_bpb(model, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
    saver = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)[0] if is_dm6l else DenseB0MuonRef(cfg)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)[0] if is_dm6l else DenseB0MuonRef(cfg)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = _eval_shard_bpb(reloaded, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: {live_c64} vs {reload_c64}"

    eng = build_dm6l_18m_engine(reloaded, global_cap=4096) if is_dm6l else StaticDenseB0Engine(reloaded, global_cap=4096)

    # Full zero-shot capability battery
    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=train_seq_len, n_8k_seqs=64, n_loops_override=1)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    dn = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024, 4096, 8192), n_trials=32)
    cot = eval_cot_ood_suite_v3(eng, tok, n_per_task=50)
    algo_500 = eval_algo_v2(reloaded, tok, clean_algo_path, max_samples=200)

    # Unseen qualitative samples
    demos = {}
    for tag, pr, stop_s in [
        ("unseen_python", "User: Write a Python function count_vowels(s) that counts vowels in a string.\nAssistant:", "User:"),
        ("unseen_ood_radd_7d", "RADD 7482916 + 5839247 ->", "\n"),
        ("unseen_ood_mod_8h", "MOD_COT S=4; +3 *2 -5 +4 *3 +1 -2 *2 ->", "\n"),
        ("unseen_qa", "User: Why is binary search faster than linear search on sorted arrays?\nAssistant:", "\n"),
    ]:
        demos[tag] = generate_text_static(eng, tok, pr, max_new_tokens=140, stop_str=stop_s).strip()

    summary = {
        "job": job_key, "label": label, "params": part["total"],
        "sft_steps": total_steps, "sft_mb": round(bytes_seen / 1e6, 2),
        "total_min": round(total_sec / 60.0, 1), "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "long_context": lc, "passkey_v2": pk, "distractor_needle_v3": dn,
        "cot_suite_v3": cot, "algo_id_clean_500m": algo_500, "demos": demos,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE {job_key}: Code2K={lc['code_2k_full']:.4f} Code8K={lc['matched_slice']['8K']['code']:.4f} Edu2K={lc['edu_2k_full']:.4f} | "
        f"PK48 EM 1K/4K/8K={pk['1K']['greedy_em_pct']:.1f}%/{pk['4K']['greedy_em_pct']:.1f}%/{pk['8K']['greedy_em_pct']:.1f}% | "
        f"DistractorNeedle 1K/4K/8K={dn['1K']['greedy_em_pct']:.1f}%/{dn['4K']['greedy_em_pct']:.1f}%/{dn['8K']['greedy_em_pct']:.1f}% | "
        f"OOD CoT={cot['ood']}"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m48_report(out_root: Path):
    entries = [
        ("25_b0_standard_18m_sftv3", "B0-Standard-18M + SFT v3 (RoPE+SwiGLU)"),
        ("24_brec_dm6l_18m_sftv3", "BReC-DM6L-18M + SFT v3 (Dual-Memory)"),
    ]
    lines = [
        "# Milestone 48 — 18M Head-to-Head SFT v3 Capabilities: Zero-Shot 8 KB Retrieval & OOD CoT",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Trained Strictly <= 2 KB Context, 2-4 Digits, 3-4 Hops)*",
        "",
        "## 1. Zero-Shot 1K / 4K / 8K Exact Retrieval (4× Beyond Training Length) & Retention",
        "",
        "| Model (`18.6M`, Post-Trained <= 2 KB) | Code 2K | Code 8K (512KB) | Edu 2K | Passkey48 EM (1K / 4K / 8K) | Distractor-Needle EM (1K / 4K / 8K) | Base 0-Leak Algo ID |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    loaded = []
    for sub, lbl in entries:
        p = out_root / sub / "summary.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        loaded.append((lbl, r))
        lc, pk, dn, a5 = r["long_context"], r["passkey_v2"], r["distractor_needle_v3"], r["algo_id_clean_500m"]
        pk_s = f"**{pk['1K']['greedy_em_pct']:.1f}% / {pk['4K']['greedy_em_pct']:.1f}% / {pk['8K']['greedy_em_pct']:.1f}%**"
        dn_s = f"**{dn['1K']['greedy_em_pct']:.1f}% / {dn['4K']['greedy_em_pct']:.1f}% / {dn['8K']['greedy_em_pct']:.1f}%**"
        lines.append(
            f"| **{lbl}** | {lc['code_2k_full']:.4f} | **{lc['matched_slice']['8K']['code']:.4f}** | {lc['edu_2k_full']:.4f} | "
            f"{pk_s} | {dn_s} | {a5['exact_match']*100:.1f}% |"
        )

    lines += [
        "",
        "## 2. True OOD Length-Generalizing CoT Reasoning (Trained 2-4d / 3-4h -> Tested 6-8d / 6-9h)",
        "",
        "| Model | ID Mean | OOD Mean | OOD MOD_COT (6-9h) | OOD TRACE_COT (6-9h) | OOD RADD LSB (6-8d) | OOD ADD_COT MSB (6-8d) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, r in loaded:
        ci, co = r["cot_suite_v3"]["id"], r["cot_suite_v3"]["ood"]
        lines.append(
            f"| **{lbl}** | {ci['mean_em_pct']:.1f}% | **{co['mean_em_pct']:.1f}%** | "
            f"**{co['mod_cot']:.1f}%** | **{co['trace_cot']:.1f}%** | **{co['radd_lsb']:.1f}%** | **{co['add_msb_cot']:.1f}%** |"
        )

    lines += ["", "## 3. Unseen Qualitative Generations", ""]
    for lbl, r in loaded:
        lines.append(f"### {lbl}")
        for tag, txt in r.get("demos", {}).items():
            lines.append(f"- **`{tag}`:** `{txt}`")
        lines.append("")

    report = "\n".join(lines) + "\n"
    (out_root / "M48_18M_CAPABILITIES.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir-500", type=str, default="data/mix_500mb")
    p.add_argument("--dir-250", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--steps", type=int, default=1500)
    args = p.parse_args()

    dir_500, dir_250, out_root = Path(args.dir_500), Path(args.dir_250), Path(args.out_dir)
    clean_algo_path = build_zero_leak_500m_algo_id(dir_500, dir_250)
    tok, tr, ve, vc, bpt, vb_np, lens_np = load_500mb_mc8k_data(dir_500, dir_250)
    train_seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    print(f"[{_ts()}] Building deterministic SFT v3 + Replay windows (seq_len={train_seq_len}, strictly <=2KB)...")
    sft_win, rep_win = build_posttrain_v3_windows(tok, tr, seq_len=train_seq_len, n_sft_windows=14000, seed=48001)
    print(f"  Built {len(sft_win):,} SFT v3 windows + {len(rep_win):,} replay windows.")

    jobs = [
        ("brec_dm6l_18m_sftv3", "BReC-DM6L-18M + SFT v3", out_root / "22_brec_dm6l_18m_500m" / "model.safetensors", out_root / "24_brec_dm6l_18m_sftv3"),
        ("b0_standard_18m_sftv3", "B0-Standard-18M + SFT v3", out_root / "23_b0_standard_18m_500m" / "model.safetensors", out_root / "25_b0_standard_18m_sftv3"),
    ]
    for key, label, ckpt, od in jobs:
        run_sft_v3_job(
            key, label, ckpt, od, tok, sft_win, rep_win, ve, vc, vb_np, lens_np,
            train_seq_len, clean_algo_path, dir_250, total_steps=args.steps, seed=42,
        )
        write_m48_report(out_root)


if __name__ == "__main__":
    main()
