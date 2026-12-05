"""
Milestone 61 — Flagship BReC-DM6L-v2-50M (61.02M total / 51.59M active, CharHead-16k) @ 1,500 MB.
Strict 1:1 matched comparison against BReC-DM6L-50M (v1, Run 27):
  - Identical data/mix_1500mb (mc16k_v1), seq_len=704, B=8x4, seed=42, LR=1.2e-3/7.5e-4, warmup=400,
    bounded char_alpha in (0,2), Z-loss=1e-4, instant NaN/spike circuit-breaker, best_ckpt/, and
    auto-resumable resume_ckpt/ every 1,500 steps.
  - Architecture: FG2-GDN2-Neg (8x32) + Dual-Depth VectorizedEngram (after_global2 + after_global4, 24+24).
Writes runs/m25_overnight/M61_50M_V2_FLAGSHIP.md upon completion.
"""
import argparse
import gc
import json
import math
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
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
    summarize_optimizer_partition,
)
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine, build_dm6l_v2_50m_model
from brec.eval_v2 import (
    _eval_shard_bpb,
    bench_compiled_decode_v2,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
)
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_m61_50m_v2(
    dir_1500: Path,
    dir_250: Path,
    out_dir: Path,
    train_mb: float = 1500.0,
    smoke_steps: int = 0,
    seed: int = 42,
    save_every: int = 1500,
    resume: bool = True,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists() and smoke_steps <= 0:
        print(f"[{_ts()}] SKIP brec_dm6l_v2_50m_1500m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    best_dir = out_dir / "best_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, vb_np, lens_np = load_1500mb_mc16k_data(dir_1500)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model, cfg = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 4
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = int(smoke_steps) if smoke_steps > 0 else max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(10, int(0.05 * total_steps)) if smoke_steps > 0 else 400

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=1.2e-3,
        adam_lr=7.5e-4,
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
    best_c64 = 999.0
    if resume and smoke_steps <= 0 and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, extra = load_v2_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        best_c64 = float(extra.get("best_c64", 999.0))
        print(f"[{_ts()}] RESUMED brec_dm6l_v2_50m_1500m from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB, best_c64={best_c64:.4f})")

    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    engram_table_p = model.engram_g2.engram_emb_table.weight.size + model.engram_g4.engram_emb_table.weight.size
    active_params = part["total"] - engram_table_p
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2],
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
        milestones = {total_steps - 1: "smoke_final"}
        log_every = 20
    else:
        milestones = {
            min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step))): "125mb",
            min(total_steps - 1, int(round(250.0 * 1_000_000 / eff_b_step))): "250mb",
            min(total_steps - 1, int(round(503.32 * 1_000_000 / eff_b_step))): "500mb",
            min(total_steps - 1, int(round(750.0 * 1_000_000 / eff_b_step))): "750mb",
            min(total_steps - 1, int(round(1000.0 * 1_000_000 / eff_b_step))): "1000mb",
            min(total_steps - 1, int(round(1250.0 * 1_000_000 / eff_b_step))): "1250mb",
            total_steps - 1: "final",
        }
        log_every = 500

    mode_str = f"SMOKE ({smoke_steps} steps)" if smoke_steps > 0 else f"FULL {train_mb:.0f} MB FLAGSHIP"
    print(
        f"\n[{_ts()}] === START BReC-DM6L-v2-50M [{mode_str}] | Total={part['total']/1e6:.2f}M (Active={active_params/1e6:.2f}M | "
        f"NorMuon={part['normuon']/1e6:.2f}M | AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}) ==="
    )
    print(
        f"  FG2-GDN2-Neg(8x32) + DualEngram(g2+g4, 24+24) + Bounded ca in (0,2) + Z-Loss=1e-4 | "
        f"LR=1.2e-3/7.5e-4 (warmup={warmup}) | no_ckpt B={micro_b}x{grad_accum} | seq_len={seq_len} | steps={total_steps}"
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    session_bytes = 0
    consec_spikes = 0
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
            bp_val = float(bp_mb.item())
            if not math.isfinite(bp_val):
                raise RuntimeError(f"CIRCUIT-BREAKER ABORT at step {step}: non-finite train_bpb={bp_val}!")
            bytes_seen += b_mb
            session_bytes += b_mb
            bpb_sum += bp_val
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)
        gn_v = float(gn.item())
        tr_bpb = bpb_sum / float(grad_accum)

        if not (math.isfinite(gn_v) and math.isfinite(tr_bpb)):
            raise RuntimeError(f"CIRCUIT-BREAKER ABORT at step {step}: non-finite gnorm={gn_v}, train_bpb={tr_bpb}!")
        if step > warmup and gn_v > 25.0:
            consec_spikes += 1
            if consec_spikes >= 5:
                raise RuntimeError(f"CIRCUIT-BREAKER ABORT at step {step}: 5 consecutive gnorm spikes > 25.0 (last={gn_v:.2f})!")
        else:
            consec_spikes = 0

        if smoke_steps > 0 and step == (total_steps // 2):
            save_v2_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader, extra_meta={"best_c64": best_c64})
            r_step, r_bytes, master_params, _ = load_v2_checkpoint(resume_dir, model, master_params, opt, loader)
            assert r_step == step + 1 and r_bytes == bytes_seen
            print(f"  [{_ts()}] [SMOKE RESUME CHECK] save/load checkpoint verified at step {step} -> next_step={r_step}")
        elif smoke_steps <= 0 and save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
            save_v2_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader, extra_meta={"best_c64": best_c64})

        if step == start_step or (step + 1) % log_every == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = session_bytes / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            ca_v = float(model.effective_char_alpha()[0].item())
            ssm_v = model.ssmax_mean()
            diag = model.diagnostic_metrics()
            rec: Dict[str, Any] = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ca": round(ca_v, 3), "ssmax_mean": round(ssm_v, 3),
                "grad_norm": round(gn_v, 4), "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
                "diag": diag,
            }
            if step in milestones:
                tag = milestones[step]
                c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
                e64 = _eval_shard_bpb(model, ve, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
                if not (math.isfinite(c64) and math.isfinite(e64)):
                    raise RuntimeError(f"CIRCUIT-BREAKER ABORT at milestone {tag}: non-finite val Code64={c64} Edu64={e64}!")
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:11s}] dm6l_v2_50m step={step:5d}/{total_steps} | {bytes_seen/1e6:6.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | {diag} | gnorm={gn_v:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if smoke_steps <= 0 and c64 < best_c64:
                    best_c64 = c64
                    best_dir.mkdir(parents=True, exist_ok=True)
                    saver_b, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
                    saver_b.update(master_params)
                    mx.eval(saver_b.parameters())
                    saver_b.save_weights(str(best_dir / "model.safetensors"))
                    (best_dir / "best_meta.json").write_text(json.dumps({"step": step, "tag": tag, "code64": c64, "edu64": e64}, indent=2))
                    del saver_b
                if tag == "500mb" and c64 > 0.80:
                    raise RuntimeError(f"CIRCUIT-BREAKER ABORT at 500mb: Code64={c64:.4f} > 0.80 divergence gate!")
            else:
                eta_h = ((total_steps - step - 1) * (dt / max(1, step - start_step + 1))) / 3600.0
                print(
                    f"  [{_ts()}] dm6l_v2_50m step={step:5d}/{total_steps} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | gnorm={gn_v:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s | ETA={eta_h:.2f}h"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = session_bytes / max(1e-6, total_sec)

    live_c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    saver, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = _eval_shard_bpb(reloaded, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    eng = build_dm6l_v2_50m_engine(reloaded, global_cap=4096)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    decode_v2 = {"bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)}

    if smoke_steps > 0:
        est_hrs = (1_500_000_000.0 / max(1.0, avg_bps)) / 3600.0
        smoke_sum = {
            "mode": "smoke", "smoke_steps": smoke_steps, "params": part["total"], "active_params": active_params,
            "seq_len": seq_len, "bpt": round(bpt, 5), "peak_gb": round(peak_gb, 2),
            "avg_bps": round(avg_bps, 0), "est_hrs_1500mb": round(est_hrs, 2),
            "live_vs_reload_diff": round(parity_diff, 6), "final_code64": reload_c64,
            "decode_v2": decode_v2,
        }
        (out_dir / "smoke_summary.json").write_text(json.dumps(smoke_sum, indent=2))
        print(f"\n[{_ts()}] SMOKE TEST PASSED: {json.dumps(smoke_sum, indent=2)}")
        return smoke_sum

    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    max_16k_c = min(32, len(vc) // (seq_len * 8))
    max_16k_e = min(32, len(ve) // (seq_len * 8))
    lc["16K_code"] = _eval_shard_bpb(reloaded, vc[: max_16k_c * seq_len * 8], lens_mx, seq_len * 8, batch_size=1)["bpb"]
    lc["16K_edu"] = _eval_shard_bpb(reloaded, ve[: max_16k_e * seq_len * 8], lens_mx, seq_len * 8, batch_size=1)["bpb"]

    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    algo_1500 = eval_algo_v2(reloaded, tok, dir_1500 / "eval_algo_id_clean_1500m.json", max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, dir_250 / "eval_algo_ood.json", max_samples=200)

    summary = {
        "job": "brec_dm6l_v2_50m_1500m",
        "label": "BReC-DM6L-v2-50M (FG2-GDN2-Neg + DualEngram g2+g4, CharHead-16k)",
        "params": part["total"],
        "active_params": active_params,
        "partition": {k: v for k, v in part.items() if k != "nowd_keys"},
        "train_mb": train_mb,
        "seq_len": seq_len,
        "bpt": round(bpt, 5),
        "total_hrs": round(total_sec / 3600.0, 2),
        "peak_gb": round(peak_gb, 2),
        "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.effective_char_alpha()[0].item()), 5),
        "ssmax_mean": round(reloaded.ssmax_mean(), 4),
        "diagnostics": reloaded.diagnostic_metrics(),
        "long_context": lc,
        "passkey_v2": pk,
        "algo_id_clean_1500m": algo_1500,
        "algo_ood": algo_ood,
        "decode_v2": decode_v2,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    write_m61_report(out_dir.parent)
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m61_report(out_root: Path):
    rows = []
    for sub, lbl, data_s, algo_k in [
        ("18_brec_dm6l_9m_250m", "BReC-DM6L-9M (`v1`)", "252 MB", "algo_id_clean"),
        ("38_dm6l_v23_postg2_14m_250m", "BReC-DM6L-v2-9M (`M58-A`)", "252 MB", "algo_id_clean"),
        ("42_dm6l_v24_dualeng_14m_250m", "BReC-DM6L-v2-9M (`M60-B` DualEng)", "252 MB", "algo_id_clean"),
        ("23_b0_standard_18m_500m", "B0-Standard-18M (Dense Control)", "503 MB", "algo_id_clean_500m"),
        ("22_brec_dm6l_18m_500m", "BReC-DM6L-18M (`v1`)", "503 MB", "algo_id_clean_500m"),
        ("40_brec_dm6l_v2_18m_500m", "BReC-DM6L-v2-18M (`M59`)", "503 MB", "algo_id_clean_500m"),
        ("27_brec_dm6l_50m_1500m", "BReC-DM6L-50M (`v1`, `v0.16.0`)", "1,500 MB", "algo_id_clean_1500m"),
        ("43_brec_dm6l_v2_50m_1500m", "BReC-DM6L-v2-50M (`M61` Flagship)", "1,500 MB", "algo_id_clean_1500m"),
    ]:
        p = out_root / sub / "summary.json"
        if p.exists():
            rows.append((lbl, data_s, algo_k, json.loads(p.read_text())))

    lines = [
        "# Milestone 61 — `BReC-DM6L-v1` vs `BReC-DM6L-v2` Full Scaling Curve (`9M -> 18M -> 50M`, Calibrated `eval_v2`)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Identical AMP v2 + Zero-Leak Algo + Matched 512 KB Long Context)*",
        "",
        "| Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | Algo OOD (`vt`) | 8K Decode |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, data_s, algo_k, r in rows:
        lc, ac, ao, d = r["long_context"], r[algo_k], r["algo_ood"], r["decode_v2"]["bf16_static"]
        c16 = f"**{lc['16K_code']:.4f}**" if "16K_code" in lc else "—"
        vt_ood = f"{ao['by_task']['var_trace']*100:.0f}%"
        lines.append(
            f"| **{lbl}** | {data_s} | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{d['kv_fp16_kb']:.0f} KB | **{lc['code_2k_full']:.4f}** | **{lc['matched_slice']['8K']['code']:.4f}** | {c16} | "
            f"**{lc['edu_2k_full']:.4f}** | **{ac['exact_match']*100:.1f}%** | **{ao['exact_match']*100:.1f}%** ({vt_ood}) | "
            f"{d['tok_per_sec']:.0f} tok/s |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "M61_50M_V2_FLAGSHIP.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir-1500", type=str, default="data/mix_1500mb")
    p.add_argument("--dir-250", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight/43_brec_dm6l_v2_50m_1500m")
    p.add_argument("--train-mb", type=float, default=1500.0)
    p.add_argument("--smoke-steps", type=int, default=0)
    args = p.parse_args()

    out_dir = Path("runs/m25_overnight/_smoke_m61_50m_v2") if args.smoke_steps > 0 else Path(args.out_dir)
    run_m61_50m_v2(
        Path(args.dir_1500),
        Path(args.dir_250),
        out_dir,
        train_mb=args.train_mb,
        smoke_steps=args.smoke_steps,
        resume=(args.smoke_steps <= 0),
    )


if __name__ == "__main__":
    main()
