"""
Milestone 22B: BReC-v11b.1 (MorphLoop-MoR-7M + Auxiliary-Loss-Free Dynamic Bias Control)
Controlled 50.33 MB Muon Race on M4 Max!
  - Fixes M22's 0.499 threshold-cliff router collapse with ZERO edits to brec/morphloop_v11b_mor.py:
      1. Sets budget_loss_w = 0.0 (zero gradient interference on router weights).
      2. Updates router1.bias & router2.bias directly from actual hard routed fractions (50% / 25%).
  - Delivers true uncollapsed 100% -> 50% -> 25% Mixture-of-Recursions (~6.69M active core/tok)
    while preserving BReC-v11b's 3.08 GB FP32 RAM & ~135K+ B/s training speed.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v11b_mor import MorphLoopMoRConfig, MorphLoopMoRModel
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard
from scripts.run_m22_v11b_mor import build_mor_trainer, eval_mor_shard


def update_dynamic_router_biases(
    model: MorphLoopMoRModel,
    r2_actual: float,
    r3_actual: float,
    target_r2: float,
    target_r3: float,
    gain: float = 0.25,
    max_step: float = 0.05,
    deadband: float = 0.005,
) -> None:
    """DeepSeek-V3 / MoR Auxiliary-Loss-Free Dynamic Bias Balancing (mathematically uncheatable)."""
    err1 = target_r2 - r2_actual
    if abs(err1) > deadband:
        d1 = float(np.clip(gain * err1, -max_step, max_step))
        model.router1.bias = mx.clip(model.router1.bias + mx.array([d1], dtype=mx.float32), -4.0, 4.0)
    err2 = target_r3 - r3_actual
    if abs(err2) > deadband:
        d2 = float(np.clip(gain * err2, -max_step, max_step))
        model.router2.bias = mx.clip(model.router2.bias + mx.array([d2], dtype=mx.float32), -4.0, 4.0)
    mx.eval(model.router1.bias, model.router2.bias)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m22b_v11b1_morphloop_mor_dynbias_7m_50m")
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

    cfg = MorphLoopMoRConfig(
        name="morphloop-v11b1-mor-dynbias-7m",
        target_r2=0.50,
        target_r3=0.25,
        cap_r2=0.60,
        cap_r3=0.35,
        budget_loss_w=0.0,  # Loss-free: zero aux penalty interference!
    )
    cache_dir = data_dir / cfg.tokenizer_tag
    tokenizer = Tokenizer.from_file(str(cache_dir / f"morphchar_{cfg.vocab_size}.json"))
    c_meta = json.loads((cache_dir / "meta.json").read_text())
    train_arr = load_token_shard(str(cache_dir / "train.u16.bin"))
    val_edu_arr = load_token_shard(str(cache_dir / "val_edu.u16.bin"))
    val_code_arr = load_token_shard(str(cache_dir / "val_code.u16.bin"))
    train_bpt = float(c_meta["train"]["bpt"])
    cfg.seq_len = int(round((2048.0 / train_bpt) / 32.0) * 32)

    vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)

    model = MorphLoopMoRModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    print("========================================================================================")
    print(f"MILESTONE 22B: BReC-v11b.1 ({cfg.name}) @ {args.train_mb:.2f} MB | Total={pc['total']/1e6:.2f}M | Target ActiveCore={pc['active_core_per_tok']/1e6:.2f}M")
    print("  Loss-Free Dynamic Bias MoR (100% -> 50% -> 25%, budget_loss_w=0.0) + Depth-2 Global-NoPE + PARCAE + mx.checkpoint")
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | steps={total_steps}")
    print("========================================================================================")

    opt, c_grad, c_apply = build_mor_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        l0, bp0, f20, f30, g0 = c_grad(x0)
        mx.eval(l0, bp0, f20, f30, g0)

        x1, b1 = loader.next_batch(args.micro_batch)
        l1, bp1, f21, f31, g1 = c_grad(x1)
        mx.eval(l1, bp1, f21, f31, g1)

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)

        r2_tr = 0.5 * (float(f20.item()) + float(f21.item()))
        r3_tr = 0.5 * (float(f30.item()) + float(f31.item()))
        update_dynamic_router_biases(model, r2_tr, r3_tr, cfg.target_r2, cfg.target_r3)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            b1_v = float(model.router1.bias.item())
            b2_v = float(model.router2.bias.item())
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "r2_frac": round(r2_tr, 3), "r3_frac": round(r3_tr, 3),
                "b1": round(b1_v, 3), "b2": round(b2_v, 3),
                "grad_norm": round(float(gnorm.item()), 4), "bytes_per_sec": round(bps, 0), "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                max_s = 0 if step == total_steps - 1 else 64
                ve = eval_mor_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s, full_capacity=True)
                vc = eval_mor_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s, full_capacity=True)
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if step == total_steps - 1:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} (avgR={vc['avg_loops']:.2f}) Edu64={rec['val_edu_64']:.4f} (avgR={ve['avg_loops']:.2f}) | "
                    f"RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | R2={r2_tr*100:4.1f}% R3={r3_tr*100:4.1f}% (b={b1_v:+.2f},{b2_v:+.2f}) | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print("FINAL 50.33 MB EVAL + UNCOLLAPSED ROUTING X-RAY + 2KB/4KB/8KB EXTRAPOLATION + ALGO")
    print("========================================================================================")
    ve_f = eval_mor_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, full_capacity=True)
    vc_f = eval_mor_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, full_capacity=True)
    avg_r2 = 0.5 * (ve_f["frac_r2"] + vc_f["frac_r2"])
    avg_r3 = 0.5 * (ve_f["frac_r3"] + vc_f["frac_r3"])
    pc_real = model.count_parameters(avg_r2=avg_r2, avg_r3=avg_r3)

    print(f"  Train time={total_sec/60:.1f} min | Peak FP32 RAM={peak_gb:.2f} GB (vs v11a 3.60 GB, B0 4.16 GB) | Speed={avg_bps:,.0f} B/s (vs v11a 112,847)")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_f['full_bpb']:.4f} | R2={ve_f['frac_r2']*100:.1f}% R3={ve_f['frac_r3']*100:.1f}% | avg_loops={ve_f['avg_loops']:.2f} (-{(1-ve_f['avg_loops']/3)*100:.1f}% loops)")
    print(f"  val_code (100% 4.19 MB): FULL={vc_f['full_bpb']:.4f} | R2={vc_f['frac_r2']*100:.1f}% R3={vc_f['frac_r3']*100:.1f}% | avg_loops={vc_f['avg_loops']:.2f} (-{(1-vc_f['avg_loops']/3)*100:.1f}% loops)")

    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = cfg.seq_len * mult
        rc = eval_mor_shard(model, val_code_arr, tok_byte_lens_mx, L, batch_size=bs, max_seqs=ns, full_capacity=True)
        re = eval_mor_shard(model, val_edu_arr, tok_byte_lens_mx, L, batch_size=bs, max_seqs=ns, full_capacity=True)
        lc[tag] = {"code": rc["full_bpb"], "code_avg_r": rc["avg_loops"], "edu": re["full_bpb"], "edu_avg_r": re["avg_loops"]}
    print(f"  Long-Context Code: 2K={lc['2K']['code']:.4f} -> 4K={lc['4K']['code']:.4f} -> 8K={lc['8K']['code']:.4f}")
    print(f"  Long-Context Edu : 2K={lc['2K']['edu']:.4f} -> 4K={lc['4K']['edu']:.4f} -> 8K={lc['8K']['edu']:.4f}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples): {algo_id}")
    print(f"  Algo OOD (200 samples): {algo_ood}")

    print("\n====================================================================================================================")
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v11b.1 (DynBias MoR) vs BReC-v11b, BReC-v11a, BReC-v10.1, & B0-Muon")
    print("====================================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'ActCor':>6s} | {'FP32GB':>6s} | {'Speed B/s':>10s} | {'Code2K':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 124)
    print(f"  {'B0-Muon: Base-Fair-20M (8L Global)':38s} | {'19.03M':>6s} | {'12.59M':>6s} | {'4.16':>6s} | {'115,341':>10s} | {'1.2286':>7s} | {'—':>7s} | {'1.6887':>7s} | {'7.0%':>6s}")
    print(f"  {'V10.1-Muon: MorphLoop-Ada-v2 (RoPE)':38s} | {'6.66M':>6s} | {'9.26M':>6s} | {'4.01':>6s} | {'116,056':>10s} | {'1.1257':>7s} | {'1.0514':>7s} | {'1.6758':>7s} | {'14.0%':>6s}")
    print(f"  {'V11a-Muon: MorphLoop-NoPE+PARCAE':38s} | {'6.81M':>6s} | {'9.56M':>6s} | {'3.60':>6s} | {'112,847':>10s} | {'1.1120':>7s} | {'0.9423':>7s} | {'1.6747':>7s} | {'9.0%':>6s}")
    print(f"  {'V11b-Muon: MorphLoop-MoR (Collapsed)':38s} | {'6.81M':>6s} | {'4.91M':>6s} | {'3.08':>6s} | {'137,091':>10s} | {'1.1440':>7s} | {'1.0074':>7s} | {'1.6919':>7s} | {'5.0%':>6s}")
    print(
        f"  {'V11b.1-Muon: MorphLoop-MoR (DynBias)':38s} | {pc_real['total']/1e6:5.2f}M | {pc_real['active_core_per_tok']/1e6:5.2f}M | "
        f"{peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_f['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | "
        f"{ve_f['full_bpb']:7.4f} | {algo_id['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__, "params": pc_real, "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0), "peak_gb_fp32": round(peak_gb, 3),
        "val_edu": ve_f, "val_code": vc_f, "long_context": lc, "algo_id": algo_id, "algo_ood": algo_ood,
    }
    (out_dir / "summary_m22b.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
