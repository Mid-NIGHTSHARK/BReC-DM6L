"""
Milestone 46: BReC-DM6L-Abacus-9M (9.18M) Official 251.66 MB OOD Arithmetic & Compression Showdown (~44 min).
Tests strictly causal random-offset Abacus digit-position embeddings (k ~ U[0..12], eval_shift=4)
on top of locked v0.15.0-baseline (BReC-DM6L-9M) under identical AMP v2 + calibrated eval_v2.
Writes runs/m25_overnight/M46_ABACUS_SHOWDOWN.md.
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
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
    summarize_optimizer_partition,
)
from brec.brec_dm6l_abacus import (
    BReCDM6LAbacusModel,
    StaticBReCDM6LAbacusEngine,
    make_dm6l_abacus_9m_config,
)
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


def run_m46_abacus_job(
    data_dir: Path,
    out_dir: Path,
    clean_algo_path: Path,
    train_mb: float = 251.66,
    seed: int = 42,
    save_every: int = 1500,
    resume: bool = True,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP brec_dm6l_abacus_9m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)
    shift_rng = np.random.default_rng(seed + 777)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = make_dm6l_abacus_9m_config(seq_len=seq_len)
    model = BReCDM6LAbacusModel(cfg, vb_np)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=2.0e-3, adam_lr=1.2e-3,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.08, adam_wd=0.10,
    )
    opt.init(master_params)
    mx.eval(opt.state)

    loader = ShuffledEpochTokenLoader(tr, lens_np, seq_len, seed=seed)
    start_step, bytes_seen = 0, 0
    if resume and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, extra = load_v2_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        if "shift_rng_state" in extra:
            shift_rng.bit_generator.state = extra["shift_rng_state"]
        print(f"[{_ts()}] RESUMED brec_dm6l_abacus_9m from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x, sh: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True, abacus_shift=sh)[:2],
    )
    def micro_fn(x, sh):
        (loss, bpb), grads = vg(model, x, sh)
        return loss, bpb, grads
    def apply_fp32_master(master_p, raw_grads_fp32):
        grads = tree_map(lambda g: g * inv_accum, raw_grads_fp32)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        new_master = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(new_master))
        return new_master, gnorm, opt_nm.learning_rate

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_fp32_master, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    mid_step = min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step)))
    milestones = {gate_step: "50mb_gate", mid_step: "125mb", total_steps - 1: "final"}

    print(
        f"\n[{_ts()}] === START brec_dm6l_abacus_9m (6L DualMem + Causal Abacus k~U[0..{cfg.abacus_train_max_shift}], eval={cfg.abacus_eval_shift}) | "
        f"Total={part['total']/1e6:.2f}M (NorMuon={part['normuon']/1e6:.2f}M | AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}) ==="
    )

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
            sh_np = shift_rng.integers(0, cfg.abacus_train_max_shift + 1, size=(micro_b, 1), dtype=np.int32)
            l_mb, bp_mb, g_mb = c_grad(x_mb, mx.array(sh_np, dtype=mx.int32))
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            session_bytes += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
            save_v2_checkpoint(
                resume_dir, step, bytes_seen, master_params, opt, loader,
                extra_meta={"shift_rng_state": shift_rng.bit_generator.state},
            )

        if step == start_step or (step + 1) % 750 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = session_bytes / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(grad_accum)
            ca_v = float(model.char_alpha.astype(mx.float32)[0].item())
            ssm_v = model.ssmax_mean()
            ab_rms = float(mx.sqrt(mx.mean(model.abacus_emb.weight.astype(mx.float32) ** 2)).item())
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ca": round(ca_v, 3), "ssmax_mean": round(ssm_v, 3),
                "abacus_rms": round(ab_rms, 4), "grad_norm": round(float(gn.item()), 4),
                "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] dm6l_abacus step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} abRMS={ab_rms:.4f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            else:
                print(
                    f"  [{_ts()}] dm6l_abacus step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} abRMS={ab_rms:.4f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = session_bytes / max(1e-6, total_sec)

    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    saver = BReCDM6LAbacusModel(cfg, vb_np)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = BReCDM6LAbacusModel(cfg, vb_np)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    eng = StaticBReCDM6LAbacusEngine(reloaded, global_cap=4096)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    decode_v2 = {"bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)}

    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    algo_clean = eval_algo_v2(reloaded, tok, clean_algo_path, max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, data_dir / "eval_algo_ood.json", max_samples=200)

    summary = {
        "job": "brec_dm6l_abacus_9m", "label": "BReC-DM6L-Abacus-9M (6L DualMem + Causal Abacus)",
        "params": part["total"], "partition": {k: v for k, v in part.items() if k != "nowd_keys"},
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.char_alpha.astype(mx.float32)[0].item()), 5),
        "ssmax_mean": round(reloaded.ssmax_mean(), 4),
        "abacus_rms": round(float(mx.sqrt(mx.mean(reloaded.abacus_emb.weight.astype(mx.float32) ** 2)).item()), 5),
        "long_context": lc, "passkey_v2": pk, "algo_id_clean": algo_clean, "algo_ood": algo_ood,
        "decode_v2": decode_v2,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    ms = lc["matched_slice"]
    d = decode_v2["bf16_static"]
    print(
        f"[{_ts()}] DONE brec_dm6l_abacus_9m: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"CodeFull={lc['code_2k_full']:.4f} | 512KB Code 2K->8K={ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} | "
        f"EduFull={lc['edu_2k_full']:.4f} | CleanAlgoID={algo_clean['exact_match']*100:.1f}% {algo_clean['by_task']} | "
        f"OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']} | Decode={d['tok_per_sec']:.0f} tok/s"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m46_report(out_root: Path):
    entries = [
        ("18_brec_dm6l_9m_250m", "BReC-DM6L-9M (v0.15.0 Baseline)"),
        ("21_brec_dm6l_abacus_9m_250m", "BReC-DM6L-Abacus-9M (6L DualMem + Causal Abacus)"),
        ("19_brec_dm6l_wide_11m_250m", "BReC-DM6L-WideFFN-11M (6L, d_ffn=1408)"),
    ]
    lines = [
        "# Milestone 46 — Causal Random-Offset Abacus on `BReC-DM6L-9M` @ 251.66 MB (Calibrated `eval_v2`)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — AMP v2 + eval_v2)*",
        "",
        "| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K | Code 8K (512KB) | Edu 2K | Algo ID Clean | Algo OOD Total | OOD Add (6-8d) | OOD Mod | OOD VTrace | Decode 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sub, lbl in entries:
        p = out_root / sub / "summary.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc, ac, ao, dv = r["long_context"], r["algo_id_clean"], r["algo_ood"], r["decode_v2"]
        d = dv["bf16_static"]
        obt = ao["by_task"]
        lines.append(
            f"| **{lbl}** | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"**{lc['code_2k_full']:.4f}** | {lc['matched_slice']['8K']['code']:.4f} | **{lc['edu_2k_full']:.4f}** | "
            f"**{ac['exact_match']*100:.1f}%** | **{ao['exact_match']*100:.1f}%** | "
            f"**{obt.get('multi_digit_add', 0)*100:.1f}%** | {obt.get('mod_chain', 0)*100:.1f}% | "
            f"{obt.get('var_trace', 0)*100:.1f}% | {d['tok_per_sec']:.0f} tok/s |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "M46_ABACUS_SHOWDOWN.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=251.66)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    _, clean_algo_path = audit_and_build_clean_algo_id(data_dir)
    run_m46_abacus_job(data_dir, out_root / "21_brec_dm6l_abacus_9m_250m", clean_algo_path, train_mb=args.train_mb, resume=True)
    write_m46_report(out_root)


if __name__ == "__main__":
    main()
