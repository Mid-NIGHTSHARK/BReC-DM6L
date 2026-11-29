"""
Stage 0 / Milestone 30A: BReC-v13.1-7M Clean Resumable FP32-Master AMP Anchor @ 50.33 MB (~5-6 min).
  - Fixes MLX's 0-dim BF16 scalar bug via 1-D (1,) char_alpha & rec.step_scale.
  - Uses exact flagship recipe: True FP32-Master AMP + NorMuon + 10/10/80 Prog R=1->2->3 + Anytime (0.04/0.08).
  - Supports bit-exact --resume and runs a mandatory post-save checkpoint reload parity check (<0.002 BPB).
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
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.amp_trainer import (
    ResumableTokenLoader,
    build_resumable_amp_trainer,
    load_resumable_checkpoint,
    save_resumable_checkpoint,
    to_bf16,
    to_fp32,
)
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13 import StaticV13Engine
from brec.morphloop_v13_1 import MorphLoopV131Model, make_v13_1_7m_config
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard
from scripts.run_m29b_v13_18m import target_r_10_10_80


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m30a_v13_1_anchor_7m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--peak-lr", type=float, default=2.0e-3)
    p.add_argument("--adam-lr", type=float, default=1.2e-3)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = make_v13_1_7m_config(seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = MorphLoopV131Model(cfg, vb_np)
    mx.eval(model.parameters())

    eff_b_step = bpt * (seq_len - 1) * args.micro_batch * args.grad_accum
    total_steps = max(20, int(round(args.train_mb * 1_000_000 / eff_b_step)))
    warmup = max(20, int(0.05 * total_steps))

    master_params, opt, compile_grad_for_r, c_apply, flt = build_resumable_amp_trainer(
        model, lens_mx, peak_lr=args.peak_lr, adam_lr=args.adam_lr,
        total_steps=total_steps, warmup_steps=warmup, grad_accum=args.grad_accum,
        min_ratio=0.10, weight_decay=0.05, anytime_w1=0.04, anytime_w2=0.08,
    )
    loader = ResumableTokenLoader(tr, lens_np, seq_len, seed=args.seed)

    start_step = 0
    bytes_seen = 0
    if args.resume and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, _ = load_resumable_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        print(f"[{_ts()}] RESUMED from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    flat_p = tree_flatten(master_params)
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = n_params - muon_p

    cur_r = target_r_10_10_80(start_step, total_steps)
    c_grad = compile_grad_for_r(cur_r)
    p1_end, p2_end = int(0.10 * total_steps), int(0.20 * total_steps)

    print("============================================================================================")
    print(f"MILESTONE 30A (STAGE 0): BReC-v13.1-7M AMP ANCHOR @ {args.train_mb:.2f} MB | Total={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M)")
    print("  1-D (1,) Scalars + True FP32-Master AMP + Canon-k4 + V0 + SSMax-Sink + 10/10/80 + Anytime(0.04/0.08)")
    print(f"  seq_len={seq_len} | steps={total_steps} | phases: R=1 (0..{p1_end-1}) -> R=2 ({p1_end}..{p2_end-1}) -> R=3 ({p2_end}..{total_steps-1})")
    print("============================================================================================")

    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    for step in range(start_step, total_steps):
        want_r = target_r_10_10_80(step, total_steps)
        if want_r != cur_r:
            cur_r = want_r
            del c_grad
            gc.collect()
            mx.clear_cache()
            c_grad = compile_grad_for_r(cur_r)
            print(f"  [{_ts()}] [PHASE SWITCH] step={step}/{total_steps} ({bytes_seen/1e6:.1f} MB) -> R={cur_r}")

        acc_grads = None
        bpb_sum = 0.0
        for _ in range(args.grad_accum):
            x_mb, b_mb = loader.next_batch(args.micro_batch)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            bpb_sum += float(bp_mb.item())
            if acc_grads is None:
                acc_grads = to_fp32(g_mb)
            else:
                acc_grads = tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < total_steps:
            save_resumable_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader)

        if step == start_step or (step + 1) % 250 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(args.grad_accum)
            ca_live = float(model.char_alpha.astype(mx.float32)[0].item())
            ss_live = float(model.rec.step_scale.astype(mx.float32)[0].item())
            ssmax_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s.astype(mx.float32))).item())
            print(
                f"  [{_ts()}] v13.1 (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(cur_lr.item()):.5f} | bpb={tr_bpb:.4f} | ca={ca_live:.3f} ss={ss_live:.3f} SSMax={ssmax_m:.3f} | "
                f"gnorm={float(gn.item()):.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    # Mandatory Live-vs-Reload Parity Gate (guards against any silent save/compile drift!)
    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]

    model_fp32 = MorphLoopV131Model(cfg, vb_np)
    model_fp32.update(master_params)
    mx.eval(model_fp32.parameters())
    ckpt_path = out_dir / "model.safetensors"
    model_fp32.save_weights(str(ckpt_path))

    reloaded = MorphLoopV131Model(cfg, vb_np)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    ve_f = eval_v12_1_shard(reloaded, ve, lens_mx, seq_len, n_loops_override=3)
    vc_f = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, n_loops_override=3)
    vc_r2 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, n_loops_override=2)
    depth_c = {f"R{r}": eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=r)["full_bpb"] for r in (1, 2, 3, 4)}
    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = seq_len * mult
        lc[tag] = {
            "code": eval_v12_1_shard(reloaded, vc, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
            "edu": eval_v12_1_shard(reloaded, ve, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
        }
    pk = eval_passkey_retrieval(reloaded, tok, lens_mx)
    algo_id = eval_algo_clean(reloaded, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(reloaded, tok, data_dir, "eval_algo_ood", max_samples=200)

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    eng = StaticV13Engine(reloaded, global_cap=4096)
    dec_bench = {}
    for r_m in (2, 3):
        _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=r_m)
        dec_bench[f"R{r_m}"] = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=r_m)

    r43 = depth_c["R4"] - depth_c["R3"]
    pk_s = f"{pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f}"
    print("\n==============================================================================================================================")
    print("MILESTONE 30A (STAGE 0) SCORECARD: BReC-v13.1 AMP ANCHOR vs BReC-v13 (FP32) @ 50.33 MB")
    print("==============================================================================================================================")
    print(f"  {'Model @ 50.33 MB':34s} | {'Time':>5s} | {'Speed B/s':>9s} | {'RAM':>6s} | {'Code2K':>7s} | {'CodeR2':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s} | {'PK 1K/8K':>9s} | {'R4-R3':>7s}")
    print("  " + "-" * 124)
    print(f"  {'BReC-v13 (M28B, FP32, 25/25/50)':34s} | {'7.4m':>5s} | {'113,001':>9s} | {'3.72GB':>6s} | {'1.0888':>7s} | {'1.1043':>7s} | {'0.8869':>7s} | {'1.6546':>7s} | {'6.0%':>6s} | {'3.39/3.82':>9s} | {'+0.0249':>7s}")
    print(
        f"  {'BReC-v13.1 (M30A, AMP, 10/10/80)':34s} | {total_sec/60:4.1f}m | {avg_bps:9,.0f} | {peak_gb:4.2f}GB | "
        f"{vc_f['full_bpb']:7.4f} | {vc_r2['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | {ve_f['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {pk_s:>9s} | {r43:+7.4f}"
    )
    print(
        f"\n  M4 Max BF16 StaticV13Engine 8 KB Decode: "
        f"R2={dec_bench['R2']['tok_per_sec']:.1f} tok/s ({dec_bench['R2']['kv_fp16_kb']:.1f} KB) | "
        f"R3={dec_bench['R3']['tok_per_sec']:.1f} tok/s ({dec_bench['R3']['kv_fp16_kb']:.1f} KB)"
    )
    print(f"  Final Scalars: char_alpha={float(reloaded.char_alpha.astype(mx.float32)[0].item()):.4f} | step_scale={float(reloaded.rec.step_scale.astype(mx.float32)[0].item()):.4f}")
    print(f"  Algo ID: {algo_id['by_task']} | Algo OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']}")

    summary = {
        "job": "brec_v13_1_anchor_7m_50m", "params": n_params, "train_mb": args.train_mb,
        "total_min": round(total_sec / 60.0, 2), "avg_bps": round(avg_bps, 0), "peak_gb": round(peak_gb, 2),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.char_alpha.astype(mx.float32)[0].item()), 5),
        "step_scale": round(float(reloaded.rec.step_scale.astype(mx.float32)[0].item()), 5),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk,
        "algo_id": algo_id, "algo_ood": algo_ood, "decode_8k": dec_bench,
    }
    (out_dir / "summary_m30a.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
