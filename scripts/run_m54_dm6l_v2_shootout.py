"""
Milestone 54 — BReC-DM6L-v2 Component Shootout @ 251.66 MB (~2.0-2.2 hrs total GPU).
Strict zero-confounder single-variable A/B against locked v0.15.0-baseline (18_brec_dm6l_9m_250m):
  Job 1: dm6l_v2_dar    -> runs/m25_overnight/29_dm6l_v2_dar_9m_250m
  Job 2: dm6l_v2_gdn2   -> runs/m25_overnight/30_dm6l_v2_gdn2_9m_250m
  Job 3: dm6l_v2_engram -> runs/m25_overnight/31_dm6l_v2_engram_9m_250m
Writes runs/m25_overnight/M54_DM6L_V2_SHOOTOUT.md comparing all runs side-by-side.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
    summarize_optimizer_partition,
)
from brec.brec_dm6l_m54 import StaticBReCDM6LM54Engine, build_m54_model
from brec.eval_v2 import (
    audit_and_build_clean_algo_id,
    bench_compiled_decode_v2,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
)
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_m54_job(
    job_key: str,
    label: str,
    data_dir: Path,
    out_dir: Path,
    clean_algo_path: Path,
    train_mb: float = 251.66,
    seed: int = 42,
    save_every: int = 1500,
    resume: bool = True,
    smoke_steps: int = 0,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if smoke_steps <= 0 and sum_path.exists():
        print(f"[{_ts()}] SKIP {job_key} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model, cfg = build_m54_model(job_key, seq_len, vb_np)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = int(smoke_steps) if smoke_steps > 0 else max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(5, int(0.025 * total_steps)) if smoke_steps > 0 else max(50, int(0.025 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=2.0e-3,
        adam_lr=1.2e-3,
        total_steps=total_steps,
        warmup_steps=warmup,
        min_ratio=0.05,
        muon_wd=0.08,
        adam_wd=0.10,
    )
    opt.init(master_params)
    mx.eval(opt.state)

    loader = ShuffledEpochTokenLoader(tr, lens_np, seq_len, seed=seed)
    start_step, bytes_seen = 0, 0
    if resume and smoke_steps <= 0 and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, _ = load_v2_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        print(f"[{_ts()}] RESUMED {job_key} from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2],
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

    if smoke_steps > 0:
        milestones = {total_steps - 1: "final"}
    else:
        gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
        mid_step = min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step)))
        milestones = {gate_step: "50mb_gate", mid_step: "125mb", total_steps - 1: "final"}

    print(
        f"\n[{_ts()}] === START {job_key} ({label}) | Total={part['total']/1e6:.2f}M "
        f"(NorMuon={part['normuon']/1e6:.2f}M | AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}) ==="
    )
    print(f"  AMP v2 (3-Way wd=0.0 + Shuffled Epoch Packing) | seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB)")

    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    session_bytes = 0
    metrics_path = out_dir / "metrics.jsonl"
    if start_step == 0:
        metrics_path.write_text("")

    for step in range(start_step, total_steps):
        acc_grads = None
        bpb_sum = 0.0
        for _ in range(grad_accum):
            x_mb, b_mb = loader.next_batch(micro_b)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            session_bytes += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        tr_bpb = bpb_sum / float(grad_accum)
        gn_val = float(gn.item())
        if (not math.isfinite(tr_bpb)) or (not math.isfinite(gn_val)):
            raise RuntimeError(f"[CIRCUIT-BREAKER] {job_key} diverged at step {step}: bpb={tr_bpb}, gnorm={gn_val}")

        if smoke_steps <= 0 and save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
            save_v2_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader)

        if step == start_step or (step + 1) % 750 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = session_bytes / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            ca_v = float(model.char_alpha.astype(mx.float32)[0].item())
            ssm_v = model.ssmax_mean()
            diag = model.diagnostic_metrics()
            rec: Dict[str, Any] = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4),
                "ca": round(ca_v, 3),
                "ssmax_mean": round(ssm_v, 3),
                "grad_norm": round(gn_val, 4),
                "peak_gb": round(peak_gb, 3),
                "bytes_per_sec": round(bps, 0),
                "diag": diag,
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] {job_key} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | {diag} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.50:
                    raise RuntimeError(f"{job_key} FAILED 50 MB gate: Code64={c64:.4f} > 1.50!")
            else:
                print(
                    f"  [{_ts()}] {job_key} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | gnorm={gn_val:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = session_bytes / max(1e-6, total_sec)

    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    saver, _ = build_m54_model(job_key, seq_len, vb_np)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_m54_model(job_key, seq_len, vb_np)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    if smoke_steps > 0:
        print(f"[{_ts()}] SMOKE DONE {job_key}: {avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | parity={parity_diff:.5f}")
        return {"job": job_key, "smoke_ok": True, "avg_bps": avg_bps, "peak_gb": peak_gb}

    eng = StaticBReCDM6LM54Engine(reloaded, global_cap=4096)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    decode_v2 = {"bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)}

    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    algo_clean = eval_algo_v2(reloaded, tok, clean_algo_path, max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, data_dir / "eval_algo_ood.json", max_samples=200)

    summary = {
        "job": job_key,
        "label": label,
        "params": part["total"],
        "partition": {k: v for k, v in part.items() if k != "nowd_keys"},
        "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2),
        "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.char_alpha.astype(mx.float32)[0].item()), 5),
        "ssmax_mean": round(reloaded.ssmax_mean(), 4),
        "diagnostics": reloaded.diagnostic_metrics(),
        "long_context": lc,
        "passkey_v2": pk,
        "algo_id_clean": algo_clean,
        "algo_ood": algo_ood,
        "decode_v2": decode_v2,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    ms = lc["matched_slice"]
    d = decode_v2["bf16_static"]
    print(
        f"[{_ts()}] DONE {job_key}: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"CodeFull={lc['code_2k_full']:.4f} | 512KB Code 2K->8K={ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} | "
        f"EduFull={lc['edu_2k_full']:.4f} | CleanAlgoID={algo_clean['exact_match']*100:.1f}% {algo_clean['by_task']} | "
        f"OOD={algo_ood['exact_match']*100:.1f}% | SSMax={summary['ssmax_mean']:.4f} | "
        f"Decode={d['tok_per_sec']:.0f} tok/s ({d['kv_fp16_kb']:.0f} KB, {d['prefill_ms']:.1f}ms)"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m54_report(out_root: Path):
    entries = [
        ("18_brec_dm6l_9m_250m", "BReC-DM6L-9M (v0.15.0 Locked Baseline)"),
        ("15_fair_hybrid_11m_fg2_250m", "FairHybrid-8L-11M + FG2 (8L Reference)"),
        ("29_dm6l_v2_dar_9m_250m", "M54-A: DM6L-9M + Delta-AttnRes (No V0)"),
        ("30_dm6l_v2_gdn2_9m_250m", "M54-B: DM6L-9M + FG2-GDN2-Neg"),
        ("31_dm6l_v2_engram_9m_250m", "M54-C: DM6L-9M + Engram-Lite (d_ffn=768)"),
    ]
    lines = [
        "# Milestone 54 — BReC-DM6L-v2 Component Shootout @ 251.66 MB (Calibrated `eval_v2`)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*",
        "",
        "| Model @ 251.66 MB | Params | RAM | Train B/s | SSMax | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sub, lbl in entries:
        p = out_root / sub / "summary.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc, ac, ao, pk, dv = r["long_context"], r["algo_id_clean"], r["algo_ood"], r["passkey_v2"], r["decode_v2"]
        ms = lc["matched_slice"]
        d = dv["bf16_static"]
        dec_s = f"{d['tok_per_sec']:.0f} tok/s ({d['kv_fp16_kb']:.0f} KB, {d['prefill_ms']:.1f}ms)"
        lines.append(
            f"| **{lbl}** | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | {r.get('ssmax_mean', 0.0):.3f} | "
            f"**{lc['code_2k_full']:.4f}** | {ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} ({lc['code_delta_8k_vs_2k_same_bytes']:+.4f}) | "
            f"**{lc['edu_2k_full']:.4f}** | **{ac['exact_match']*100:.1f}%** | {ao['exact_match']*100:.1f}% | "
            f"{pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f} | {dec_s} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "M54_DM6L_V2_SHOOTOUT.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=251.66)
    p.add_argument("--jobs", type=str, default="dar,gdn2,engram")
    p.add_argument("--smoke-steps", type=int, default=0)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    _, clean_algo_path = audit_and_build_clean_algo_id(data_dir)

    all_jobs = {
        "dar": ("dm6l_v2_dar", "M54-A: DM6L-9M + Delta-AttnRes (No V0)", out_root / "29_dm6l_v2_dar_9m_250m"),
        "gdn2": ("dm6l_v2_gdn2", "M54-B: DM6L-9M + FG2-GDN2-Neg", out_root / "30_dm6l_v2_gdn2_9m_250m"),
        "engram": ("dm6l_v2_engram", "M54-C: DM6L-9M + Engram-Lite (d_ffn=768)", out_root / "31_dm6l_v2_engram_9m_250m"),
    }
    wanted: List[str] = [x.strip() for x in args.jobs.split(",") if x.strip()]
    for name in wanted:
        assert name in all_jobs, f"Unknown job '{name}' (valid: {list(all_jobs)})"
        key, label, od = all_jobs[name]
        run_m54_job(
            key, label, data_dir, od, clean_algo_path,
            train_mb=args.train_mb, resume=True, smoke_steps=args.smoke_steps,
        )
        if args.smoke_steps <= 0:
            write_m54_report(out_root)


if __name__ == "__main__":
    main()
