"""
Milestone 28B: BReC-v13 Fusion (Canon-k4 + V0 Residual + Hoisted SSMax-Sink + 1/R + Prog R=1->2->3 + NorMuon)
Controlled 50.33 MB Race (~6.5 min on M4 Max) + Compiled StaticV13Engine 8 KB Decode Benchmark!
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13 import MorphLoopV13Config, MorphLoopV13Model, StaticV13Engine
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard, make_v12_1_muon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m28b_v13_fusion_7m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=2.0e-3)
    p.add_argument("--adam-lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = MorphLoopV13Config(name="brec-v13-7m", seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = MorphLoopV13Model(cfg, vb_np)
    mx.eval(model.parameters())

    eff_b_step = bpt * (seq_len - 1) * args.micro_batch * 2
    total_steps = max(20, int(round(args.train_mb * 1_000_000 / eff_b_step)))
    warmup = max(20, int(0.05 * total_steps))

    muon_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, args.peak_lr, warmup), optim.cosine_decay(args.peak_lr, max(1, total_steps - warmup), args.peak_lr * 0.10)],
        [warmup],
    )
    adam_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, args.adam_lr, warmup), optim.cosine_decay(args.adam_lr, max(1, total_steps - warmup), args.adam_lr * 0.10)],
        [warmup],
    )
    opt_nm = NorMuon(learning_rate=muon_sched, momentum=0.95, beta2=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])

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
        return gnorm, opt_nm.learning_rate

    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=args.seed)

    # Tuned Progressive Loop Curriculum: 25% R=1 -> 25% R=2 -> 50% R=3
    p1_end = int(0.25 * total_steps)
    p2_end = int(0.50 * total_steps)
    cur_r = 1
    c_grad = _compile_grad_for_r(cur_r)

    print("========================================================================================")
    print(f"MILESTONE 28B: BReC-v13 FUSION @ {args.train_mb:.2f} MB | Total={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M)")
    print("  Canon-k4 + V0 Residual + Hoisted SSMax-Sink + 16B CharHead + 1/R + Prog R=1->2->3 (25/25/50) + NorMuon")
    print(f"  seq_len={seq_len} | steps={total_steps} | phases: R=1 (0..{p1_end-1}) -> R=2 ({p1_end}..{p2_end-1}) -> R=3 ({p2_end}..{total_steps-1})")
    print("========================================================================================")

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        want_r = 1 if step < p1_end else (2 if step < p2_end else 3)
        if want_r != cur_r:
            cur_r = want_r
            del c_grad
            gc.collect()
            mx.clear_cache()
            c_grad = _compile_grad_for_r(cur_r)
            print(f"  [{_ts()}] [PHASE SWITCH] step={step}/{total_steps} ({bytes_seen/1e6:.1f} MB) -> R={cur_r}")

        x0, b0 = loader.next_batch(args.micro_batch)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(args.micro_batch)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 250 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            ss_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s)).item())
            print(
                f"  [{_ts()}] v13 (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(cur_lr.item()):.5f} | bpb={tr_bpb:.4f} | SSMax={ss_m:.3f} | gnorm={float(gn.item()):.3f} | "
                f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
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

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    eng = StaticV13Engine(model, global_cap=4096)
    dec_bench = {}
    for r_m in (2, 3):
        _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=r_m)
        dec_bench[f"R{r_m}"] = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=r_m)

    print("\n==============================================================================================================================")
    print("MILESTONE 28B FINAL SCORECARD: BReC-v13 FUSION vs BReC-v12.1 & ALL M28 SOLO LABS @ 50.33 MB")
    print("==============================================================================================================================")
    print(f"  {'Model @ 50.33 MB':34s} | {'Time':>5s} | {'Speed B/s':>9s} | {'RAM':>6s} | {'Code2K':>7s} | {'CodeR2':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s} | {'PK 1K/8K':>9s} | {'R4-R3':>7s}")
    print("  " + "-" * 124)
    print(f"  {'Anchor: BReC-v12.1 (M26B)':34s} | {'8.1m':>5s} | {'103,786':>9s} | {'3.45GB':>6s} | {'1.1083':>7s} | {'—':>7s} | {'0.9099':>7s} | {'1.6728':>7s} | {'6.5%':>6s} | {'3.69/4.00':>9s} | {'+0.0297':>7s}")
    print(f"  {'Lab A: Prog R=1->2->3 + 1/R':34s} | {'6.2m':>5s} | {'134,798':>9s} | {'3.44GB':>6s} | {'1.1109':>7s} | {'1.1248':>7s} | {'0.9201':>7s} | {'1.6697':>7s} | {'5.0%':>6s} | {'3.35/3.82':>9s} | {'+0.0253':>7s}")
    print(f"  {'Lab B: Canon-k4 + V0 Residual':34s} | {'8.9m':>5s} | {'94,226':>9s} | {'3.73GB':>6s} | {'1.1074':>7s} | {'1.1371':>7s} | {'0.9134':>7s} | {'1.6728':>7s} | {'15.5%':>6s} | {'3.28/3.63':>9s} | {'+0.0290':>7s}")
    print(f"  {'Lab C: NorMuon Optimizer':34s} | {'7.9m':>5s} | {'106,302':>9s} | {'3.44GB':>6s} | {'1.1039':>7s} | {'1.1304':>7s} | {'0.9000':>7s} | {'1.6704':>7s} | {'6.5%':>6s} | {'3.48/3.76':>9s} | {'+0.0245':>7s}")
    pk_s = f"{pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f}"
    r43 = depth_c["R4"] - depth_c["R3"]
    print(
        f"  {'BReC-v13 FUSION (A+B+C)':34s} | {total_sec/60:4.1f}m | {avg_bps:9,.0f} | {peak_gb:4.2f}GB | "
        f"{vc_f['full_bpb']:7.4f} | {vc_r2['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | {ve_f['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {pk_s:>9s} | {r43:+7.4f}"
    )
    print(
        f"\n  M4 Max StaticV13Engine 8 KB Decode: "
        f"Fused R=2={dec_bench['R2']['tok_per_sec']:.1f} tok/s ({dec_bench['R2']['kv_fp16_kb']:.1f} KB) | "
        f"Fused R=3={dec_bench['R3']['tok_per_sec']:.1f} tok/s ({dec_bench['R3']['kv_fp16_kb']:.1f} KB)"
    )
    print(f"  Algo ID Breakdown: {algo_id['by_task']} | Algo OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']}")

    summary = {
        "config": cfg.__dict__, "params": n_params, "total_min": round(total_sec / 60.0, 2),
        "avg_bps": round(avg_bps, 0), "peak_gb": round(peak_gb, 2),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk,
        "algo_id": algo_id, "algo_ood": algo_ood, "decode_8k": dec_bench,
    }
    (out_dir / "summary_m28b.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
