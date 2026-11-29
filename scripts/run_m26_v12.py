"""
Milestone 26: BReC-v12-7M (Asymmetric Elastic SSMax-Sink MorphLoop, ~6.93M Params)
Controlled 50.33 MB Muon Race on M4 Max!
  - Pre-compiles 3 static Elastic-Depth gradient graphs (R=2: 45%, R=3: 40%, R=4: 15%, mean R=2.70)
    with ZERO recompilation and ZERO router collapse.
  - Evaluates R=2/3/4 full validation BPB, R=1..6 Depth X-Ray (testing R=4 drift cure!),
    2K->4K->8K Extrapolation, 1K/4K/8K Passkey Retrieval, Algo ID/OOD, and M4 Max Fused R=2/3/4 Decode.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Optional

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v12 import MorphLoopV12Config, MorphLoopV12Model, StaticV12Engine
from brec.muon import Muon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard
from scripts.run_m25_overnight import eval_passkey_retrieval


def make_v12_muon_filter(vocab_size: int):
    def _is_muon(path: str, param: mx.array) -> bool:
        if param.ndim != 2 or min(param.shape) < 32 or max(param.shape) >= vocab_size:
            return False
        low = path.lower()
        for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "lora", "film", "sink", "ssmax", "lm_head"):
            if skip in low:
                return False
        return True
    return _is_muon


def build_v12_elastic_trainer(
    model: MorphLoopV12Model,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_ratio: float = 0.10,
    muon_wd: float = 0.05,
):
    muon_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, peak_lr, warmup_steps), optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * min_ratio)],
        [warmup_steps],
    )
    adam_sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, adam_lr, warmup_steps), optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * min_ratio)],
        [warmup_steps],
    )
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=muon_wd, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    flt = make_v12_muon_filter(model.cfg.vocab_size)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [flt])

    def _make_grad_graph(n_loops: int):
        def loss_fn(m, x):
            loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True, n_loops_override=n_loops, use_checkpoint=m.cfg.use_checkpoint)
            return loss, bpb
        vg = nn.value_and_grad(model, loss_fn)
        def micro_fn(x):
            (loss, bpb), grads = vg(model, x)
            return loss, bpb, grads
        return mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])

    grad_graphs = {r: _make_grad_graph(r) for r in (2, 3, 4)}

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, grad_graphs, c_apply, flt


def eval_v12_shard(
    model: MorphLoopV12Model,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    n_loops_override: int = 3,
    max_seqs: int = 0,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    bs = min(batch_size, max(1, n_seq))
    n_batches = max(1, n_seq // bs)

    cum_nll, cum_bytes = 0.0, 0.0
    bpb_64 = None
    for bi in range(n_batches):
        x = mx.array(windows[bi * bs : (bi + 1) * bs], dtype=mx.int32)
        _, bpb, nb = model.compute_loss(
            x, tok_byte_lens_mx, include_mtp=False, n_loops_override=n_loops_override, use_checkpoint=False
        )
        mx.eval(bpb, nb)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc
        if (bi + 1) * bs == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    return {"full_bpb": round(full_bpb, 4), "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m26_v12_morphloop_7m_50m")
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

    cfg = MorphLoopV12Config()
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

    model = MorphLoopV12Model(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters(avg_loops=2.70)

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    opt, grad_graphs, c_apply, flt = build_v12_elastic_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )
    flat_p = tree_flatten(model.trainable_parameters())
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = sum(v.size for k, v in flat_p if not flt(k, v))

    print("========================================================================================")
    print(f"MILESTONE 26: BReC-v12 ({cfg.name}) @ {args.train_mb:.2f} MB | Total={pc['total']/1e6:.2f}M (Muon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M)")
    print(f"  Asymmetric FFN (Outer={cfg.d_ffn_outer} / Inner={cfg.d_ffn_inner}) + LoRA-Q(r={cfg.lora_rank})+FiLM + SSMax-Sink + Elastic R in {{2,3,4}}")
    print(f"  ActiveCore: avg(R=2.70)={pc['active_core_avg']/1e6:.2f}M | R=2:{pc['active_core_r2']/1e6:.2f}M | R=3:{pc['active_core_r3']/1e6:.2f}M (vs v11a 9.56M)")
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | steps={total_steps}")
    print("========================================================================================")

    rng_r = np.random.default_rng(args.seed + 777)
    r_counts = {2: 0, 3: 0, 4: 0}
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        # Deterministic warm-start first 3 steps across all 3 graphs so compile cost is amortized at t=0
        r_step = (2, 3, 4)[step] if step < 3 else int(rng_r.choice([2, 3, 4], p=[0.45, 0.40, 0.15]))
        r_counts[r_step] += 1
        c_grad = grad_graphs[r_step]

        x0, b0 = loader.next_batch(args.micro_batch)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)

        x1, b1 = loader.next_batch(args.micro_batch)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            ss_mean = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s)).item())
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "r_step": r_step, "train_bpb": round(tr_bpb, 4), "ssmax_mean": round(ss_mean, 3),
                "grad_norm": round(float(gnorm.item()), 4), "bytes_per_sec": round(bps, 0), "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                max_s = 0 if step == total_steps - 1 else 64
                ve = eval_v12_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3, max_seqs=max_s)
                vc = eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3, max_seqs=max_s)
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if step == total_steps - 1:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64(R3)={rec['val_code_64']:.4f} Edu64(R3)={rec['val_edu_64']:.4f} | "
                    f"SSMax={ss_mean:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} (R={r_step}) | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | SSMax={ss_mean:.3f} | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    mean_r = sum(k * v for k, v in r_counts.items()) / max(1, sum(r_counts.values()))
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print("FINAL 50.33 MB EVAL + DEPTH X-RAY (R=1..6) + 2KB/4KB/8KB + PASSKEY + ALGO + DECODE")
    print("========================================================================================")
    ve_r3 = eval_v12_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    vc_r3 = eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    vc_r2 = eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=2)
    vc_r4 = eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=4)
    ve_r4 = eval_v12_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=4)

    depth_edu = {f"R{r}": eval_v12_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4, 5, 6)}
    depth_code = {f"R{r}": eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4, 5, 6)}

    print(f"  Train time={total_sec/60:.1f} min | mean_R={mean_r:.2f} {r_counts} | Peak FP32 RAM={peak_gb:.2f} GB (vs v11a 3.60 GB) | Speed={avg_bps:,.0f} B/s (vs v11a 112,847)")
    print(f"  val_edu  (100% 4.19 MB): R3={ve_r3['full_bpb']:.4f} | R4={ve_r4['full_bpb']:.4f} | Depth R=1..6={depth_edu}")
    print(f"  val_code (100% 4.19 MB): R2={vc_r2['full_bpb']:.4f} | R3={vc_r3['full_bpb']:.4f} | R4={vc_r4['full_bpb']:.4f} | Depth R=1..6={depth_code}")

    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = cfg.seq_len * mult
        rc = eval_v12_shard(model, val_code_arr, tok_byte_lens_mx, L, batch_size=bs, n_loops_override=3, max_seqs=ns)["full_bpb"]
        re = eval_v12_shard(model, val_edu_arr, tok_byte_lens_mx, L, batch_size=bs, n_loops_override=3, max_seqs=ns)["full_bpb"]
        lc[tag] = {"code": rc, "edu": re}
    print(f"  Long-Context Code (R3): 2K={lc['2K']['code']:.4f} -> 4K={lc['4K']['code']:.4f} -> 8K={lc['8K']['code']:.4f}")
    print(f"  Long-Context Edu  (R3): 2K={lc['2K']['edu']:.4f} -> 4K={lc['4K']['edu']:.4f} -> 8K={lc['8K']['edu']:.4f}")

    pk = eval_passkey_retrieval(model, tokenizer, tok_byte_lens_mx)
    print(f"  Passkey Retrieval (1K/4K/8K): {pk}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples): {algo_id}")
    print(f"  Algo OOD (200 samples): {algo_ood}")

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    eng = StaticV12Engine(model, global_cap=4096)
    dec_bench = {}
    for r_m in (2, 3, 4):
        _ = eng.generate_fixed_tokens(tokenizer, pr_8k, n_tokens=64, n_loops=r_m)
        dec_bench[f"R{r_m}"] = eng.generate_fixed_tokens(tokenizer, pr_8k, n_tokens=256, n_loops=r_m)
    print(
        f"  M4 Max 8 KB Decode: "
        f"Fused R=2={dec_bench['R2']['tok_per_sec']:.1f} tok/s ({dec_bench['R2']['kv_fp16_kb']:.1f} KB) | "
        f"Fused R=3={dec_bench['R3']['tok_per_sec']:.1f} tok/s ({dec_bench['R3']['kv_fp16_kb']:.1f} KB) | "
        f"Fused R=4={dec_bench['R4']['tok_per_sec']:.1f} tok/s ({dec_bench['R4']['kv_fp16_kb']:.1f} KB)"
    )

    print("\n==============================================================================================================================")
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v12 vs BReC-v11a, BReC-v10.1, B0-Muon-mc8k (50MB), & B0-Muon-16k")
    print("==============================================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'ActCor':>6s} | {'FP32GB':>6s} | {'Speed B/s':>10s} | {'Code2K':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'R4-R3':>7s}")
    print("  " + "-" * 124)
    print(f"  {'B0-Muon: Base-Fair-20M (16k BPE)':38s} | {'19.03M':>6s} | {'12.59M':>6s} | {'4.16':>6s} | {'115,341':>10s} | {'1.2286':>7s} | {'—':>7s} | {'1.6887':>7s} | {'—':>7s}")
    print(f"  {'V10.1-Muon: MorphLoop-Ada-v2 (RoPE)':38s} | {'6.66M':>6s} | {'9.26M':>6s} | {'4.01':>6s} | {'116,056':>10s} | {'1.1257':>7s} | {'1.0514':>7s} | {'1.6758':>7s} | {'+0.015':>7s}")
    print(f"  {'V11a-Muon: MorphLoop-NoPE+PARCAE':38s} | {'6.81M':>6s} | {'9.56M':>6s} | {'3.60':>6s} | {'112,847':>10s} | {'1.1120':>7s} | {'0.9423':>7s} | {'1.6747':>7s} | {'+0.025':>7s}")
    r4_diff = depth_code["R4"] - depth_code["R3"]
    print(
        f"  {'V12-Muon: Asym-Elastic-SSMax-Sink':38s} | {pc['total']/1e6:5.2f}M | {pc['active_core_avg']/1e6:5.2f}M | "
        f"{peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_r3['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | "
        f"{ve_r3['full_bpb']:7.4f} | {r4_diff:+7.4f}"
    )

    summary = {
        "config": cfg.__dict__, "params": pc, "mean_r_train": round(mean_r, 3), "r_counts": r_counts,
        "total_sec": round(total_sec, 1), "avg_bytes_per_sec": round(avg_bps, 0), "peak_gb_fp32": round(peak_gb, 3),
        "val_edu_r3": ve_r3, "val_edu_r4": ve_r4, "val_code_r2": vc_r2, "val_code_r3": vc_r3, "val_code_r4": vc_r4,
        "depth_r1_to_r6": {"edu64": depth_edu, "code64": depth_code},
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood, "decode_8k": dec_bench,
    }
    (out_dir / "summary_m26.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
