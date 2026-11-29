"""
Milestone 16: Full 251.66 MB Grand Rematch — BReC-v9.1 (MorphLoop-v2-7M, 6.66M Params, R=3, 1 Global KV)
head-to-head against frozen B0 (19.18M), B1 (37.11M), R4c (19.03M), and MorphChar-v4-7M (6.74M)!
  - Exact 251.66 MB byte parity on cached data/mix_250mb/mc8k_v3/ (zero tokenizer wait).
  - Intermediate checkpoints & evals at 25 MB, 50 MB, 125 MB, and 251.66 MB.
  - Final 100% 4.19 MB full-shard eval + Test-Time Depth Scaling X-Ray (R=1, R=2, R=3, R=4) +
    CharHead X-Ray + 200 ID & 200 OOD Algo EM + 4 Demos + Real M4 Max Multi-Context KV Benchmark
    at 512 B, 4,096 B, and 8,192 B!
"""
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v2 import (
    MorphLoopV2Config,
    MorphLoopV2Model,
    generate_morphloop_v2_kv_cached,
)
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
try:
    from scripts.run_m11_morphchar_v4 import eval_algo_clean
    from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard
    from scripts.run_m15b_morphloop_v2 import _is_muon_v2_matrix, eval_v2_shard
except ModuleNotFoundError:
    from run_m11_morphchar_v4 import eval_algo_clean
    from run_m12_pareto import GeneralTokenLoader, load_token_shard
    from run_m15b_morphloop_v2 import _is_muon_v2_matrix, eval_v2_shard


def build_morphloop_250m_trainer(
    model: MorphLoopV2Model,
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
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_v2_matrix])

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


def run_long_context_kv_benchmark(ml_model: MorphLoopV2Model, mc_tok: Tokenizer, data_dir: Path) -> Dict[str, Any]:
    print("\n========================================================================================")
    print("REAL M4 MAX LONG-CONTEXT KV-CACHE BENCHMARK: MorphLoop-v2-7M vs B0-20M (512B / 4KB / 8KB)")
    print("========================================================================================")
    meta = json.loads((data_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])
    b0 = DenseB0MuonRef(DenseB0RefConfig(seq_len=4096))
    b0_ckpt = Path("runs/m12a_b0_20m_muon_50m/model.safetensors")
    if b0_ckpt.exists():
        b0.load_weights(str(b0_ckpt))
    mx.eval(b0.parameters())

    base_para = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. Sliding-window attention "
        "combined with a single pinned global memory bank prevents KV-cache memory from growing linearly across "
        "every layer during long-context Python and technical prose generation. "
    )
    results = {}
    print(f"  {'Context':8s} | {'Model':36s} | {'Live KV (FP16)':>14s} | {'Ratio vs B0':>11s} | {'Prefill':>8s} | {'Decode B/s':>10s}")
    print("  " + "-" * 100)
    for tag, target_b in [("512 B", 256), ("4096 B", 3840), ("8192 B", 7936)]:
        pr = (base_para * 40)[:target_b]
        _, _ = generate_morphloop_v2_kv_cached(ml_model, mc_tok, pr, max_new_bytes=256)
        r_ml = [generate_morphloop_v2_kv_cached(ml_model, mc_tok, pr, max_new_bytes=256)[1] for _ in range(2)]
        _, _ = generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)
        r_b0 = [generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)[1] for _ in range(2)]

        kv_ml = r_ml[0]["kv_fp16_kb"]
        kv_b0 = r_b0[0]["kv_fp16_kb"]
        bps_ml = float(np.median([r["decode_bytes_per_sec"] for r in r_ml]))
        bps_b0 = float(np.median([r["decode_bytes_per_sec"] for r in r_b0]))
        ratio = kv_ml / max(1e-6, kv_b0)
        print(f"  {tag:8s} | {'B0: Base-Fair-20M (8 Global)':36s} | {kv_b0:11.1f} KB | {'1.00x':>11s} | {r_b0[0]['prefill_ms']:6.1f}ms | {bps_b0:10.1f}")
        print(f"  {tag:8s} | {'BReC-v9.1: MorphLoop-v2-7M (1 Glob)':36s} | {kv_ml:11.1f} KB | {ratio:10.2f}x | {r_ml[0]['prefill_ms']:6.1f}ms | {bps_ml:10.1f}")
        results[tag] = {
            "b0_kv_kb": kv_b0,
            "ml_kv_kb": kv_ml,
            "kv_ratio": round(ratio, 3),
            "b0_bps": round(bps_b0, 1),
            "ml_bps": round(bps_ml, 1),
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m16_v91_morphloop_v2_7m_250m")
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

    cfg = MorphLoopV2Config()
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

    model = MorphLoopV2Model(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(50, int(0.025 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    print("========================================================================================")
    print(f"MILESTONE 16 GRAND REMATCH: BReC-v9.1 ({cfg.name}, R=3, 1 Global KV) @ {args.train_mb:.2f} MB")
    print(f"  Params={pc['total']/1e6:.2f}M (CharHead={pc['char_head']/1e6:.2f}M | Core4Blk={pc['core']/1e6:.2f}M | MTP={pc['mtp']/1e6:.2f}M)")
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | total_steps={total_steps} (warmup={warmup_steps})")
    print("========================================================================================")

    opt, c_grad, c_apply = build_morphloop_250m_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps, min_lr_ratio=0.05, muon_wd=0.08
    )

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

        is_ms = step in eval_milestones
        if step == 0 or (step + 1) % 500 == 0 or is_ms:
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
            if is_ms:
                tag = eval_milestones[step]
                max_s = 0 if tag == "250mb" else 64
                ve = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                vc = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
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
                    f"train_bpb={rec['train_bpb']:.4f} | alpha={rec['char_alpha']:.3f} | "
                    f"gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print("FINAL 251.66 MB FULL-SHARD EVAL + DEPTH X-RAY (R=1..4) + CHAR X-RAY + ALGO + DEMOS")
    print("========================================================================================")
    ve_final = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len)
    vc_final = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len)

    ve_zc = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, zero_char=True, max_seqs=64)
    vc_zc = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, zero_char=True, max_seqs=64)
    ve_ze = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, zero_eid=True, max_seqs=64)
    vc_ze = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, zero_eid=True, max_seqs=64)

    depth_edu = {}
    depth_code = {}
    for r_val in (1, 2, 3, 4):
        depth_edu[f"R{r_val}"] = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r_val, max_seqs=64)["full_bpb"]
        depth_code[f"R{r_val}"] = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r_val, max_seqs=64)["full_bpb"]

    scales = [round(float(v), 3) for v in model.loop_step_scale.tolist()]
    injs = [round(float(v), 3) for v in model.loop_inj_gate.tolist()]
    print(f"  Train time={total_sec/60:.1f} min | char_alpha={float(model.char_alpha.item()):.4f} | step_scales={scales} | inj_gates={injs}")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f}")
    print(f"  Depth Scaling Edu64  : {depth_edu}")
    print(f"  Depth Scaling Code64 : {depth_code}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples, R=3): {algo_id}")
    print(f"  Algo OOD (200 samples, R=3): {algo_ood}")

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

    kv_bench = run_long_context_kv_benchmark(model, tokenizer, data_dir)

    print("\n===============================================================================================================")
    print("251.66 MB GRAND REMATCH SCORECARD: BReC-v9.1 (MorphLoop-v2-7M) vs BReC-v8.1 (7M), B0 (19M), B1 (37M), & R4c")
    print("===============================================================================================================")
    print(f"  {'Model @ 251.66 MB Exact Byte Parity':38s} | {'Params':>6s} | {'KV@4K':>6s} | {'KV@8K':>6s} | {'RAM GB':>6s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s} | {'AddEM':>6s} | {'OOD EM':>6s}")
    print("  " + "-" * 128)
    print(f"  {'B0: Base-Fair-20M (16k BPE, AdamW)':38s} | {'19.18M':>6s} | {'1.00x':>6s} | {'1.00x':>6s} | {'3.99':>6s} | {'0.9286':>8s} | {'1.4730':>7s} | {'23.0%':>6s} | {'0.0%':>6s} | {'11.5%':>6s}")
    print(f"  {'B1: Base-Fair-36M (16k BPE, AdamW)':38s} | {'37.11M':>6s} | {'1.25x':>6s} | {'1.25x':>6s} | {'5.65':>6s} | {'0.8877':>8s} | {'1.4369':>7s} | {'20.5%':>6s} | {'0.0%':>6s} | {'7.0%':>6s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Byte)':38s} | {'19.03M':>6s} | {'0.36x':>6s} | {'0.36x':>6s} | {'4.43':>6s} | {'1.2766':>8s} | {'1.7019':>7s} | {'42.0%':>6s} | {'71.0%':>6s} | {'8.5%':>6s}")
    print(f"  {'BReC-v8.1: MorphChar-v4-7M (4 Glob)':38s} | {'6.74M':>6s} | {'0.54x':>6s} | {'0.54x':>6s} | {'3.57':>6s} | {'0.9030':>8s} | {'1.4804':>7s} | {'72.5%':>6s} | {'97.1%':>6s} | {'15.5%':>6s}")
    print(
        f"  {'BReC-v9.1: MorphLoop-v2-7M (1 Glob)':38s} | {pc['total']/1e6:5.2f}M | {kv_bench['4096 B']['kv_ratio']:5.2f}x | "
        f"{kv_bench['8192 B']['kv_ratio']:5.2f}x | {peak_gb:6.2f} | {vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {algo_id['by_task']['multi_digit_add']*100:5.1f}% | {algo_ood['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "scaling_curve": curve,
        "val_edu": ve_final,
        "val_code": vc_final,
        "depth_scaling": {"edu64": depth_edu, "code64": depth_code},
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "step_scales": scales,
            "inj_gates": injs,
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
        "kv_bench": kv_bench,
    }
    (out_dir / "summary_m16.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
