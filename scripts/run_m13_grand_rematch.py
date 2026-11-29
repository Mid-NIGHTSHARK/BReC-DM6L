"""
Milestone 13: The Full 251.66 MB Grand Rematch — BReC-v8.1 (MorphChar-v4-7M, 6.74M Params)
head-to-head against frozen B0 (19.18M), B1 (37.11M), and R4c (19.03M) on Apple M4 Max!
  - Exact 251.66 MB byte parity on data/mix_250mb/train.bin (reuses cached mc8k_v3 shards).
  - Logs intermediate scaling curve at 25 MB, 50 MB, 125 MB, and 251.66 MB (with checkpoints).
  - Final 100% Full-Shard 4.19 MB val_edu & val_code exact-byte BPB + X-Ray (0_CHAR / 0_EID) +
    200 ID & 200 OOD Algo EM (all 3 tasks) + 4 Demo Prompts + 1-Pass Lossless Speculative stats.
  - Real M4 Max Incremental KV-Cached Inference Benchmark (ms/byte, bytes/sec, live KV KB)
    comparing MorphChar-v4-7M (6.74M, 4 KV banks) vs B0-20M (19.03M, 8 KV banks)!
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import extract_vocab_byte_tables
from brec.muon import Muon
from brec.pareto_m12 import (
    DenseB0MuonRef,
    DenseB0RefConfig,
    MorphCharTinyConfig,
    MorphCharV4TinyModel,
)
from scripts.run_m8_morphchar import eval_full_shard
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, _is_muon_hidden_matrix, load_token_shard


def build_rematch_trainer(
    model: MorphCharV4TinyModel,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
    muon_wd: float = 0.08,
):
    muon_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * min_lr_ratio),
        ],
        [warmup_steps],
    )
    adam_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, adam_lr, warmup_steps),
            optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * min_lr_ratio),
        ],
        [warmup_steps],
    )
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=muon_wd, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_hidden_matrix])

    def loss_fn(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = nn.value_and_grad(model, loss_fn)

    def micro_grad_fn(x: mx.array):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def run_kv_inference_benchmark(
    mc_model: MorphCharV4TinyModel,
    mc_tok: Tokenizer,
    data_dir: Path,
    b0_ckpt: Path,
):
    print("\n====================================================================================")
    print("REAL M4 MAX INCREMENTAL KV-CACHED INFERENCE BENCHMARK (256B PROMPT + 256B DECODE)")
    print("====================================================================================")
    bench_prompt = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. When generating long "
        "sequences of Python code and technical prose, reducing KV-cache size directly enables"
    )
    # Warmup + 3 timed runs for MorphChar-v4-7M
    _, _ = generate_greedy_kv_cached(mc_model, mc_tok, bench_prompt, max_new_bytes=256)
    mc_runs = [generate_greedy_kv_cached(mc_model, mc_tok, bench_prompt, max_new_bytes=256)[1] for _ in range(3)]
    mc_bps = float(np.median([r["decode_bytes_per_sec"] for r in mc_runs]))
    mc_ms_b = float(np.median([r["ms_per_byte"] for r in mc_runs]))
    mc_pre = float(np.median([r["prefill_ms"] for r in mc_runs]))
    mc_kv_kb = mc_runs[0]["kv_fp16_kb"]

    # Compare directly against B0-20M (loaded from M12A if available, else freshly initialized exact 19.03M weights)
    meta = json.loads((data_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])
    b0_model = DenseB0MuonRef(DenseB0RefConfig())
    if b0_ckpt.exists():
        b0_model.load_weights(str(b0_ckpt))
    mx.eval(b0_model.parameters())
    _, _ = generate_greedy_kv_cached(b0_model, b0_tok, bench_prompt, max_new_bytes=256)
    b0_runs = [generate_greedy_kv_cached(b0_model, b0_tok, bench_prompt, max_new_bytes=256)[1] for _ in range(3)]
    b0_bps = float(np.median([r["decode_bytes_per_sec"] for r in b0_runs]))
    b0_ms_b = float(np.median([r["ms_per_byte"] for r in b0_runs]))
    b0_pre = float(np.median([r["prefill_ms"] for r in b0_runs]))
    b0_kv_kb = b0_runs[0]["kv_fp16_kb"]

    print(f"  {'Model (Incremental KV-Cache, FP32)':38s} | {'Params':>6s} | {'Banks':>5s} | {'Live KV(FP16)':>13s} | {'Prefill':>8s} | {'ms/byte':>7s} | {'Decode B/s':>10s}")
    print("  " + "-" * 104)
    print(f"  {'B0: Base-Fair-20M (16k BPE, 8L)':38s} | {'19.03M':>6s} | {'8':>5s} | {b0_kv_kb:10.1f} KB | {b0_pre:6.1f}ms | {b0_ms_b:7.3f} | {b0_bps:10.1f}")
    print(f"  {'BReC-v8.1: MorphChar-v4-7M (Folded)':38s} | {'6.74M':>6s} | {'4':>5s} | {mc_kv_kb:10.1f} KB | {mc_pre:6.1f}ms | {mc_ms_b:7.3f} | {mc_bps:10.1f}")
    print(f"  => Real Wall-Clock Decode Speedup: {mc_bps / max(1e-6, b0_bps):.2f}x | Real Live KV-Cache Ratio: {mc_kv_kb / max(1e-6, b0_kv_kb):.2f}x")
    return {
        "mc_v4_7m": {"decode_bps": round(mc_bps, 1), "ms_per_byte": round(mc_ms_b, 3), "prefill_ms": round(mc_pre, 2), "kv_fp16_kb": mc_kv_kb},
        "b0_20m": {"decode_bps": round(b0_bps, 1), "ms_per_byte": round(b0_ms_b, 3), "prefill_ms": round(b0_pre, 2), "kv_fp16_kb": b0_kv_kb},
        "speedup_vs_b0": round(mc_bps / max(1e-6, b0_bps), 2),
        "live_kv_ratio_vs_b0": round(mc_kv_kb / max(1e-6, b0_kv_kb), 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m13_v81_morphchar_v4_7m_250m")
    p.add_argument("--train-mb", type=float, default=251.66)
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

    cfg = MorphCharTinyConfig()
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

    model = MorphCharV4TinyModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(50, int(0.025 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    print("====================================================================================")
    print(f"MILESTONE 13 GRAND REMATCH: BReC-v8.1 ({cfg.name}) @ {args.train_mb:.2f} MB")
    print(f"  Params={pc['total']/1e6:.2f}M (CharHead8k={pc['char_head']/1e6:.2f}M | Core8L={pc['core']/1e6:.2f}M | MTP1={pc['mtp']/1e6:.2f}M)")
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | total_steps={total_steps} (warmup={warmup_steps})")
    print("====================================================================================")

    opt, c_grad, c_apply = build_rematch_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps, min_lr_ratio=0.05, muon_wd=0.08
    )

    # Scheduled scaling-curve checkpoints (25 MB, 50 MB, 125 MB, 251.66 MB)
    eval_milestones = {
        max(1, int(round(25.17e6 / eff_bytes_per_step)) - 1): "25mb",
        max(1, int(round(50.33e6 / eff_bytes_per_step)) - 1): "50mb",
        max(1, int(round(125.83e6 / eff_bytes_per_step)) - 1): "125mb",
        total_steps - 1: "250mb",
    }

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    curve = []

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)

        x1, b1 = loader.next_batch(args.micro_batch)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        bytes_seen += b0 + b1

        is_milestone = step in eval_milestones
        if step == 0 or (step + 1) % 500 == 0 or is_milestone:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb_val = 0.5 * (float(bp0.item()) + float(bp1.item()))
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if is_milestone:
                tag = eval_milestones[step]
                max_s = 0 if tag == "250mb" else 64
                ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=max_s)
                vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=max_s)
                rec["milestone"] = tag
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if tag == "250mb":
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                else:
                    model.save_weights(str(out_dir / f"ckpt_{tag}.safetensors"))
                curve.append(rec)
                print(
                    f"  [MILESTONE {tag:5s} | step={step:4d} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"alpha={rec['char_alpha']:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | alpha={rec['char_alpha']:.3f} | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n====================================================================================")
    print("FINAL 251.66 MB FULL-SHARD 4.19 MB EVAL + X-RAY + 200 ID / 200 OOD ALGO + DEMOS")
    print("====================================================================================")
    ve_final = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    vc_final = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    ve_zc = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    vc_zc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    ve_ze = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
    vc_ze = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)

    print(f"  Learned char_alpha={float(model.char_alpha.item()):.4f} | Train time={total_sec/60:.1f} min")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that"),
        ("english_2", "In modern computer architecture, memory bandwidth"),
        ("python", "def fibonacci(n):\n    if"),
        ("python_2", "def binary_search(arr, target):\n    left, right ="),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + 1-Pass Lossless Speculative B/pass:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, _ = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.7, top_p=0.9, use_speculative=False)
        _, spec_st = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.0, use_speculative=True)
        demos[tag] = {"text": txt, "spec_stats": spec_st}
        print(f"    [{tag:9s} | spec={spec_st['bytes_per_pass']:.2f} B/pass]: {txt.replace(chr(10), '\\n')}")

    kv_bench = run_kv_inference_benchmark(
        model, tokenizer, data_dir, Path("runs/m12a_b0_20m_muon_50m/model.safetensors")
    )

    act_per_byte = ((pc["core"] + cfg.vocab_size * cfg.d_model) / max(1.0, train_bpt)) / 1e6
    print("\n==========================================================================================================")
    print("251.66 MB GRAND REMATCH SCORECARD: BReC-v8.1 (6.74M) vs FROZEN B0 (19.2M), B1 (37.1M), & R4c (19.0M)")
    print("==========================================================================================================")
    print(f"  {'Model @ 251.66 MB Exact Byte Parity':36s} | {'Params':>6s} | {'Act/B':>5s} | {'KV':>5s} | {'RAM GB':>6s} | {'Speed B/s':>10s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s} | {'AddEM':>6s} | {'OOD EM':>6s}")
    print("  " + "-" * 130)
    print(f"  {'B0: Base-Fair-20M (16k BPE, AdamW)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'1.00x':>5s} | {'3.99':>6s} | {'110,538':>10s} | {'0.9286':>8s} | {'1.4730':>7s} | {'23.0%':>6s} | {'0.0%':>6s} | {'11.5%':>6s}")
    print(f"  {'B1: Base-Fair-36M (16k BPE, AdamW)':36s} | {'37.11M':>6s} | {'12.15M':>5s} | {'1.25x':>5s} | {'5.65':>6s} | {'66,400':>10s} | {'0.8877':>8s} | {'1.4369':>7s} | {'20.5%':>6s} | {'0.0%':>6s} | {'7.0%':>6s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Byte)':36s} | {'19.03M':>6s} | {'6.27M':>5s} | {'0.36x':>5s} | {'4.43':>6s} | {'108,037':>10s} | {'1.2766':>8s} | {'1.7019':>7s} | {'42.0%':>6s} | {'71.0%':>6s} | {'8.5%':>6s}")
    print(
        f"  {'BReC-v8.1: MorphChar-v4-7M (MUON)':36s} | {pc['total']/1e6:5.2f}M | {act_per_byte:4.2f}M | "
        f"{kv_bench['live_kv_ratio_vs_b0']:4.2f}x | {peak_gb:6.2f} | {avg_bps:10,.0f} | "
        f"{vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {algo_id['by_task']['multi_digit_add']*100:5.1f}% | {algo_ood['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "act_m_per_byte": round(act_per_byte, 3),
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "scaling_curve": curve,
        "val_edu": ve_final,
        "val_code": vc_final,
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
        "kv_inference_bench": kv_bench,
    }
    (out_dir / "summary_m13.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
