"""
Milestone 14: BReC-v8.2 (MorphChar-v4-27M) Mixed-Precision Scale-Up (FP32-Master + BF16-Compute + Muon).
  - Architecture: 27.00M params (d=512, 10L, 8Q/2KV, d_head=64, 2:1 Shared-KV => 5 banks,
    QK-RMSNorm, Per-Head Attention Gates, ReLU^2=1792, Full-Rank CharHead-8k 256+256=512, Soft-MTP K=1).
  - Precision: FP32 master weights & optimizer states + BF16 forward/backward compute (5.36 GB RAM, ~96 KB/s).
  - Evaluation: Frozen 100% full-shard 4.19 MB val_edu & val_code + 200 ID / 200 OOD Algo EM at
    251.66 MB (exact parity vs B0/B1/7M) and 503.32 MB + Real M4 Max KV-Cached Inference Benchmark.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Tuple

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


def get_morphchar_27m_config(seq_len: int = 736) -> MorphCharTinyConfig:
    return MorphCharTinyConfig(
        name="morphchar-v4-27m",
        vocab_size=8192,
        max_token_bytes=12,
        d_char=24,
        char_hidden=256,   # 256 + 256 = 512 => 100% FULL RANK!
        id_rank=256,
        d_model=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,      # d_head = 64
        d_ffn=1792,        # 2-matrix ReLU^2 MLP
        kv_share_every=2,  # 5 KV banks across 10 layers
        use_qk_norm=True,
        seq_len=seq_len,
        rope_theta=10000.0,
        mtp_heads=1,
        mtp_weight=0.5,
        tokenizer_tag="mc8k_v3",
    )


def _to_bf16(tree):
    return tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, tree)


def build_amp_muon_trainer(
    model: MorphCharV4TinyModel,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
    muon_wd: float = 0.08,
):
    """FP32 Master Weights + FP32 Optimizer State + BF16 Forward/Backward Compiled Microbatch Trainer."""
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

    def loss_bf16(bf16_params, x):
        model.update(bf16_params)
        loss, bpb, _ = model.compute_loss(x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = mx.value_and_grad(loss_bf16)

    def micro_grad_amp(bf16_params, x: mx.array):
        (loss, bpb), g_bf16 = vg(bf16_params, x)
        return loss, bpb, g_bf16

    def apply_two_grads_fp32(g0_bf16, g1_bf16):
        grads = tree_map(lambda a, b: 0.5 * (a.astype(mx.float32) + b.astype(mx.float32)), g0_bf16, g1_bf16)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_amp)
    c_apply = mx.compile(apply_two_grads_fp32, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def step_amp_accum2(model, opt, c_grad, c_apply, x0: mx.array, x1: mx.array) -> Tuple[float, float, float]:
    """Run one exact FP32-master / BF16-compute 2-microbatch step, restoring FP32 master weights cleanly."""
    p_fp32 = model.trainable_parameters()
    p_bf16 = _to_bf16(p_fp32)
    mx.eval(p_bf16)

    l0, bp0, g0 = c_grad(p_bf16, x0)
    mx.eval(l0, bp0, g0)
    l1, bp1, g1 = c_grad(p_bf16, x1)
    mx.eval(l1, bp1, g1)

    model.update(p_fp32)
    gnorm, cur_lr = c_apply(g0, g1)
    mx.eval(model.state, opt.state, gnorm, cur_lr)
    return 0.5 * (float(bp0.item()) + float(bp1.item())), float(gnorm.item()), float(cur_lr.item())


def run_kv_inference_benchmark_27m(
    m27: MorphCharV4TinyModel,
    mc_tok: Tokenizer,
    ref_dir: Path,
):
    print("\n========================================================================================")
    print("REAL M4 MAX INCREMENTAL KV-CACHED INFERENCE BENCHMARK (256B PROMPT + 256B DECODE)")
    print("========================================================================================")
    bench_prompt = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. When generating long "
        "sequences of Python code and technical prose, reducing KV-cache size directly enables"
    )
    meta = json.loads((ref_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])

    def _bench(model, tok, use_bf16: bool):
        if use_bf16:
            model.set_dtype(mx.bfloat16)
            mx.eval(model.parameters())
        _, _ = generate_greedy_kv_cached(model, tok, bench_prompt, max_new_bytes=256)
        runs = [generate_greedy_kv_cached(model, tok, bench_prompt, max_new_bytes=256)[1] for _ in range(3)]
        return {
            "decode_bps": round(float(np.median([r["decode_bytes_per_sec"] for r in runs])), 1),
            "ms_per_byte": round(float(np.median([r["ms_per_byte"] for r in runs])), 3),
            "prefill_ms": round(float(np.median([r["prefill_ms"] for r in runs])), 2),
            "kv_banks": int(runs[0]["kv_banks"]),
            "kv_fp16_kb": runs[0]["kv_fp16_kb"],
        }

    r27_fp32 = _bench(m27, mc_tok, use_bf16=False)
    # Benchmark BF16 on a fresh copy so we don't alter master FP32 model
    m27_bf16 = MorphCharV4TinyModel(m27.cfg, np.asarray(m27._vocab_bytes))
    m27_bf16.update(m27.parameters())
    r27_bf16 = _bench(m27_bf16, mc_tok, use_bf16=True)

    b0 = DenseB0MuonRef(DenseB0RefConfig())
    b0_ckpt = Path("runs/m12a_b0_20m_muon_50m/model.safetensors")
    if b0_ckpt.exists():
        b0.load_weights(str(b0_ckpt))
    mx.eval(b0.parameters())
    rb0_fp32 = _bench(b0, b0_tok, use_bf16=False)

    print(f"  {'Model (Incremental KV-Cache)':40s} | {'Params':>6s} | {'Banks':>5s} | {'Live KV(FP16)':>13s} | {'Prefill':>8s} | {'ms/byte':>7s} | {'Decode B/s':>10s}")
    print("  " + "-" * 106)
    print(f"  {'B0: Base-Fair-20M (FP32, 8L, 16k BPE)':40s} | {'19.03M':>6s} | {rb0_fp32['kv_banks']:5d} | {rb0_fp32['kv_fp16_kb']:10.1f} KB | {rb0_fp32['prefill_ms']:6.1f}ms | {rb0_fp32['ms_per_byte']:7.3f} | {rb0_fp32['decode_bps']:10.1f}")
    print(f"  {'MorphChar-v4-27M (FP32, 10L, 5-bank)':40s} | {'27.00M':>6s} | {r27_fp32['kv_banks']:5d} | {r27_fp32['kv_fp16_kb']:10.1f} KB | {r27_fp32['prefill_ms']:6.1f}ms | {r27_fp32['ms_per_byte']:7.3f} | {r27_fp32['decode_bps']:10.1f}")
    print(f"  {'MorphChar-v4-27M (BF16, 10L, 5-bank)':40s} | {'27.00M':>6s} | {r27_bf16['kv_banks']:5d} | {r27_bf16['kv_fp16_kb']:10.1f} KB | {r27_bf16['prefill_ms']:6.1f}ms | {r27_bf16['ms_per_byte']:7.3f} | {r27_bf16['decode_bps']:10.1f}")
    print(f"  => 27M Live KV-Cache vs 19M B0: {r27_fp32['kv_fp16_kb'] / max(1e-6, rb0_fp32['kv_fp16_kb']):.2f}x (10L 27M uses LESS KV than 8L 19M B0!)")
    return {"b0_fp32": rb0_fp32, "mc27_fp32": r27_fp32, "mc27_bf16": r27_bf16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_500mb")
    p.add_argument("--ref-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m14_v82_morphchar_v4_27m_500m")
    p.add_argument("--train-mb", type=float, default=503.32)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--peak-lr", type=float, default=1.8e-3)
    p.add_argument("--adam-lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mc_dir = data_dir / "mc8k_v3"
    ref_mc_dir = ref_dir / "mc8k_v3"
    c_meta = json.loads((mc_dir / "meta.json").read_text())
    tokenizer = Tokenizer.from_file(str(ref_mc_dir / "morphchar_8192.json"))

    train_arr = load_token_shard(str(mc_dir / "train.u16.bin"))
    val_edu_arr = load_token_shard(str(ref_mc_dir / "val_edu.u16.bin"))
    val_code_arr = load_token_shard(str(ref_mc_dir / "val_code.u16.bin"))
    train_bpt = float(c_meta["train"]["bpt"])

    seq_len = int(round((2048.0 / train_bpt) / 32.0) * 32)
    cfg = get_morphchar_27m_config(seq_len=seq_len)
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

    print("========================================================================================")
    print(f"MILESTONE 14 SCALE-UP: BReC-v8.2 ({cfg.name}) @ {args.train_mb:.2f} MB (FP32-Master + BF16-AMP + Muon)")
    print(f"  Params={pc['total']/1e6:.2f}M (CharHead8k={pc['char_head']/1e6:.2f}M | Core10L_5KV={pc['core']/1e6:.2f}M | MTP1={pc['mtp']/1e6:.2f}M)")
    print(f"  seq_len={cfg.seq_len} (~{exact_b_per_seq:.0f} B) | eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2) | steps={total_steps} (warmup={warmup_steps})")
    print("========================================================================================")

    opt, c_grad, c_apply = build_amp_muon_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps, min_lr_ratio=0.05, muon_wd=0.08
    )

    eval_milestones = {}
    for mb, tag in [(50.33, "50mb"), (125.83, "125mb"), (251.66, "250mb")]:
        if mb < args.train_mb - 10.0:
            eval_milestones[max(1, int(round(mb * 1e6 / eff_bytes_per_step)) - 1)] = tag
    eval_milestones[total_steps - 1] = "final"

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    curve = []

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        x1, b1 = loader.next_batch(args.micro_batch)
        tr_bpb_val, gnorm_val, cur_lr_val = step_amp_accum2(model, opt, c_grad, c_apply, x0, x1)
        bytes_seen += b0 + b1

        is_ms = step in eval_milestones
        if step == 0 or (step + 1) % 500 == 0 or is_ms:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(cur_lr_val, 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "grad_norm": round(gnorm_val, 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if is_ms:
                tag = eval_milestones[step]
                full_eval = tag in ("250mb", "final")
                max_s = 0 if full_eval else 64
                ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=max_s)
                vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=max_s)
                rec["milestone"] = tag
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if full_eval:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                if tag != "final":
                    model.save_weights(str(out_dir / f"ckpt_{tag}.safetensors"))
                if tag == "250mb":
                    a_id_250 = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_id", max_samples=200)
                    a_ood_250 = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_ood", max_samples=200)
                    rec["algo_id_em"] = a_id_250["exact_match"]
                    rec["algo_id_add"] = a_id_250["by_task"]["multi_digit_add"]
                    rec["algo_ood_em"] = a_ood_250["exact_match"]
                    print(
                        f"  [MILESTONE 250mb | step={step:4d} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f}] "
                        f"CodeFull={vc['full_bpb']:.4f} EduFull={ve['full_bpb']:.4f} | "
                        f"AlgoID={a_id_250['exact_match']*100:.1f}% (Add={a_id_250['by_task']['multi_digit_add']*100:.1f}%) "
                        f"OOD={a_ood_250['exact_match']*100:.1f}% | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                    )
                else:
                    print(
                        f"  [MILESTONE {tag:5s} | step={step:4d} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f}] "
                        f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                        f"alpha={rec['char_alpha']:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                    )
                curve.append(rec)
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

    print("\n========================================================================================")
    print(f"FINAL {args.train_mb:.2f} MB FULL-SHARD 4.19 MB EVAL + X-RAY + 200 ID / 200 OOD ALGO + DEMOS")
    print("========================================================================================")
    ve_final = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    vc_final = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    ve_zc = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    vc_zc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    ve_ze = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
    vc_ze = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)

    print(f"  Learned char_alpha={float(model.char_alpha.item()):.4f} | Train time={total_sec/60:.1f} min")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f}")

    algo_id = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_ood", max_samples=200)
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

    kv_bench = run_kv_inference_benchmark_27m(model, tokenizer, ref_dir)
    act_per_byte = ((pc["core"] + cfg.vocab_size * cfg.d_model) / max(1.0, train_bpt)) / 1e6
    kv_ratio = kv_bench["mc27_fp32"]["kv_fp16_kb"] / max(1e-6, kv_bench["b0_fp32"]["kv_fp16_kb"])

    print("\n==========================================================================================================")
    print("SCALING SCORECARD: BReC-v8.2 (27.0M) vs BReC-v8.1 (6.74M), B0 (19.2M), & B1 (37.1M)")
    print("==========================================================================================================")
    print(f"  {'Model':38s} | {'Data':>6s} | {'Params':>6s} | {'KV':>5s} | {'RAM GB':>6s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s} | {'AddEM':>6s} | {'OOD EM':>6s}")
    print("  " + "-" * 124)
    print(f"  {'B0: Base-Fair-20M (16k BPE, AdamW)':38s} | {'252MB':>6s} | {'19.18M':>6s} | {'1.00x':>5s} | {'3.99':>6s} | {'0.9286':>8s} | {'1.4730':>7s} | {'23.0%':>6s} | {'0.0%':>6s} | {'11.5%':>6s}")
    print(f"  {'B1: Base-Fair-36M (16k BPE, AdamW)':38s} | {'252MB':>6s} | {'37.11M':>6s} | {'1.25x':>5s} | {'5.65':>6s} | {'0.8877':>8s} | {'1.4369':>7s} | {'20.5%':>6s} | {'0.0%':>6s} | {'7.0%':>6s}")
    print(f"  {'BReC-v8.1: MorphChar-v4-7M (MUON)':38s} | {'252MB':>6s} | {'6.74M':>6s} | {'0.54x':>5s} | {'3.57':>6s} | {'0.9030':>8s} | {'1.4804':>7s} | {'72.5%':>6s} | {'97.1%':>6s} | {'15.5%':>6s}")
    print(
        f"  {'BReC-v8.2: MorphChar-v4-27M (AMP+MUON)':38s} | {f'{args.train_mb:.0f}MB':>6s} | {pc['total']/1e6:5.2f}M | "
        f"{kv_ratio:4.2f}x | {peak_gb:6.2f} | {vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {algo_id['by_task']['multi_digit_add']*100:5.1f}% | {algo_ood['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "act_m_per_byte": round(act_per_byte, 3),
        "live_kv_ratio_vs_b0": round(kv_ratio, 3),
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb": round(peak_gb, 3),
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
    (out_dir / "summary_m14.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
