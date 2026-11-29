"""
Milestone 28: BReC-v13 4-Way Isolated 50.33 MB Ablation Lab (~28 min total on M4 Max).
Every single run shares the EXACT same data/mix_250mb/mc8k_v3 shard, seed=42, batch size, and eval harness:
  - Lab A (A_prog_r123)  : BReC-v12.1-Fast + Progressive Loop Curriculum (35% R=1 -> 25% R=2 -> 40% R=3) + 1/R Scaling
  - Lab B (B_canon_vres) : BReC-v12.1-Fast + Canon-k4 Causal Convs + Cross-Layer Value Residuals
  - Lab C (C_normuon)    : BReC-v12.1-Fast + NorMuon Optimizer (Neuron-Normalized Muon)
  - Lab D (D_mhc_n2)     : BReC-v12.1-Fast + DeepSeek mHC (n=2 Manifold-Constrained Dual-Stream Core)
Writes unified promotion table to runs/m28_v13_lab/V13_LAB_REPORT.md.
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
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v12_1 import MorphLoopV121Config
from brec.morphloop_v12_1_fast import MorphLoopV121FastModel
from brec.morphloop_v13_lab import MorphLoopV13BCanonVResModel, MorphLoopV13DmHCModel
from brec.muon import Muon
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard, make_v12_1_muon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def apply_1_over_r_scaling(model: MorphLoopV121FastModel):
    """Tightens recurrent residual init scale from 1/sqrt(R) -> 1/R (2026 looped-LM stability proof)."""
    R = float(max(1, model.cfg.n_loops))
    factor = (1.0 / R) / (1.0 / math.sqrt(R))  # = 1/sqrt(R)
    for blk in (model.rec.loop_local, model.rec.loop_global):
        blk.o_proj.weight = blk.o_proj.weight * factor
        blk.ffn.w_down.weight = blk.ffn.w_down.weight * factor
    mx.eval(model.parameters())


def run_single_lab_job(
    job_key: str,
    title: str,
    data_dir: Path,
    out_dir: Path,
    train_mb: float = 50.33,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_key} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = MorphLoopV121Config(name=f"brec-v13-{job_key}", seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    if job_key == "B_canon_vres":
        model = MorphLoopV13BCanonVResModel(cfg, vb_np)
    elif job_key == "D_mhc_n2":
        model = MorphLoopV13DmHCModel(cfg, vb_np)
    else:
        model = MorphLoopV121FastModel(cfg, vb_np)
        if job_key == "A_prog_r123":
            apply_1_over_r_scaling(model)
    mx.eval(model.parameters())

    micro_b = 8
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(20, int(0.05 * total_steps))

    muon_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, 2.0e-3, warmup), optim.cosine_decay(2.0e-3, max(1, total_steps - warmup), 2.0e-4)],
        [warmup],
    )
    adam_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, 1.2e-3, warmup), optim.cosine_decay(1.2e-3, max(1, total_steps - warmup), 1.2e-4)],
        [warmup],
    )
    if job_key == "C_normuon":
        opt_2d = NorMuon(learning_rate=muon_sched, momentum=0.95, beta2=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    else:
        opt_2d = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    opt = optim.MultiOptimizer([opt_2d, opt_adam], [flt])

    flat_p = tree_flatten(model.trainable_parameters())
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = n_params - muon_p

    def _compile_grad_for_r(n_loops: int):
        vg = nn.value_and_grad(
            model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, n_loops_override=n_loops, use_checkpoint=True)[:2]
        )
        def micro_fn(x):
            (loss, bpb), grads = vg(model, x)
            return loss, bpb, grads
        return mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_2d.learning_rate

    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)

    # Progressive Loop Curriculum phase schedule for Lab A (35% R=1 -> 25% R=2 -> 40% R=3)
    p1_end = int(0.35 * total_steps)
    p2_end = int(0.60 * total_steps)
    cur_r = 1 if job_key == "A_prog_r123" else 3
    c_grad = _compile_grad_for_r(cur_r)

    print(f"\n[{_ts()}] === START {job_key}: {title} | Params={n_params/1e6:.2f}M (2D={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) | steps={total_steps} ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        if job_key == "A_prog_r123":
            want_r = 1 if step < p1_end else (2 if step < p2_end else 3)
            if want_r != cur_r:
                cur_r = want_r
                del c_grad
                gc.collect()
                mx.clear_cache()
                c_grad = _compile_grad_for_r(cur_r)
                print(f"  [{_ts()}] [CURRICULUM PHASE SWITCH] step={step}/{total_steps} ({bytes_seen/1e6:.1f} MB) -> R={cur_r}")

        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            print(
                f"  [{_ts()}] {job_key} (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(cur_lr.item()):.5f} | bpb={tr_bpb:.4f} | gnorm={float(gn.item()):.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_v12_1_shard(model, ve, lens_mx, seq_len, n_loops_override=3)
    vc_f = eval_v12_1_shard(model, vc, lens_mx, seq_len, n_loops_override=3)
    vc_r2 = eval_v12_1_shard(model, vc, lens_mx, seq_len, n_loops_override=2)
    depth_c = {f"R{r}": eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=r)["full_bpb"] for r in (1, 2, 3, 4)}
    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = seq_len * mult
        lc[tag] = {
            "code": eval_v12_1_shard(model, vc, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
            "edu": eval_v12_1_shard(model, ve, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
        }
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    summary = {
        "job": job_key, "title": title, "params": n_params, "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 2), "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE {job_key}: Time={total_sec/60:.2f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"Code2K={vc_f['full_bpb']:.4f} (R2={vc_r2['full_bpb']:.4f}) | Code8K={lc['8K']['code']:.4f} | "
        f"Edu2K={ve_f['full_bpb']:.4f} | AlgoID={algo_id['exact_match']*100:.1f}% | PK 1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f}"
    )
    del model, opt, c_grad, c_apply
    gc.collect()
    mx.clear_cache()
    return summary


def write_lab_report(out_root: Path):
    jobs = [
        ("A_prog_r123", "Lab A: Progressive R=1->2->3 + 1/R"),
        ("B_canon_vres", "Lab B: Canon-k4 + Value Residual"),
        ("C_normuon", "Lab C: NorMuon Optimizer"),
        ("D_mhc_n2", "Lab D: mHC (n=2 Dual-Stream Core)"),
    ]
    lines = [
        "# Milestone 28 — BReC-v13 4-Way Isolated 50.33 MB Ablation Lab Report",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Exact Single-Variable Isolation vs BReC-v12.1)*",
        "",
        "| Variant @ 50.33 MB | Params | Time | Speed B/s | FP32 RAM | Code 2K | Code R2 | Code 8K | Edu 2K | Algo ID | PK 1K/8K BPB | R4-R3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Anchor: BReC-v12.1 (M26B)** | 6.83M | 8.1m | 103,786 | 3.45 GB | **1.1083** | — | **0.9099** | **1.6728** | 6.5% | 3.69 / 4.00 | +0.0297 |",
    ]
    for key, label in jobs:
        p = out_root / key / "summary.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc = r["long_context"]
        pk = r["passkey"]
        dc = r["depth_code64"]
        r43 = dc["R4"] - dc["R3"]
        pk_s = f"{pk['1K']['ans_bpb']:.2f} / {pk['8K']['ans_bpb']:.2f}"
        lines.append(
            f"| **{label}** | {r['params']/1e6:.2f}M | {r['total_min']:.1f}m | {r['avg_bps']:,.0f} | "
            f"{r['peak_gb']:.2f} GB | **{r['code_full']:.4f}** | {r['code_r2_full']:.4f} | "
            f"**{lc['8K']['code']:.4f}** | **{r['edu_full']:.4f}** | {r['algo_id']['exact_match']*100:.1f}% | "
            f"{pk_s} | {r43:+.4f} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "V13_LAB_REPORT.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m28_v13_lab")
    p.add_argument("--train-mb", type=float, default=50.33)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    jobs = [
        ("A_prog_r123", "Progressive Loop Curriculum (R=1->2->3) + 1/R Residual Scaling"),
        ("B_canon_vres", "Canon-k4 Causal Convs + Cross-Layer Value Residuals"),
        ("C_normuon", "NorMuon (Neuron-Normalized Muon) Optimizer"),
        ("D_mhc_n2", "DeepSeek mHC (n=2 Manifold-Constrained Dual-Stream Core)"),
    ]
    for key, title in jobs:
        run_single_lab_job(key, title, data_dir, out_root / key, train_mb=args.train_mb)
    write_lab_report(out_root)


if __name__ == "__main__":
    main()
