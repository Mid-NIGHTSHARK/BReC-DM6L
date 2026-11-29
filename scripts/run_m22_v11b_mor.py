"""
Milestone 22: BReC-v11b (MorphLoop-MoR-7M, 6.81M Params | ~7.67M Active Core/Tok)
Controlled 50.33 MB Muon Race on M4 Max!
  - Tests Strictly Causal Mixture-of-Recursions (100% -> 50% -> 25%) + Recursion-Wise KV Caching
    on top of BReC-v11a (SWA-RoPE + Depth-2 Global-NoPE + PARCAE + mx.checkpoint).
  - Measures:
      1. REAL wall-clock training speedup (B/s) & FP32 RAM reduction vs BReC-v11a & B0-Muon.
      2. Exact 4.19 MB Code/Edu BPB + True Long-Context Extrapolation (2KB / 4KB / 8KB).
      3. Routing diagnostics (actual fraction of tokens entering Loop 2 & Loop 3 on Code & Edu).
      4. 200 ID / 200 OOD Algo EM.
"""
import argparse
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
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v11b_mor import MorphLoopMoRConfig, MorphLoopMoRModel
from brec.muon import Muon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard


def _is_muon_mor_matrix(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "router", "lm_head"):
        if skip in path:
            return False
    return True


def build_mor_trainer(
    model: MorphLoopMoRModel,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
):
    muon_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
        ],
        [warmup_steps],
    )
    adam_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, adam_lr, warmup_steps),
            optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * 0.1),
        ],
        [warmup_steps],
    )
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_mor_matrix])

    def loss_fn(m, x):
        loss, bpb, _, f2, f3 = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True, use_checkpoint=m.cfg.use_checkpoint)
        return loss, (bpb, f2, f3)

    vg = nn.value_and_grad(model, loss_fn)

    def micro_grad_fn(x: mx.array):
        (loss, (bpb, f2, f3)), grads = vg(model, x)
        return loss, bpb, f2, f3, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def eval_mor_shard(
    model: MorphLoopMoRModel,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    max_seqs: int = 0,
    full_capacity: bool = True,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    if n_seq < batch_size:
        batch_size = max(1, n_seq)
    n_batches = max(1, n_seq // batch_size)

    cum_nll, cum_bytes, f2_sum, f3_sum = 0.0, 0.0, 0.0, 0.0
    bpb_64 = None
    for bi in range(n_batches):
        x = mx.array(windows[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        _, bpb, nb, f2, f3 = model.compute_loss(
            x, tok_byte_lens_mx, include_mtp=False, use_checkpoint=False, full_capacity=full_capacity
        )
        mx.eval(bpb, nb, f2, f3)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc
        f2_sum += float(f2.item())
        f3_sum += float(f3.item())
        if (bi + 1) * batch_size == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    avg_r2 = f2_sum / n_batches
    avg_r3 = f3_sum / n_batches
    return {
        "full_bpb": round(full_bpb, 4),
        "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4),
        "frac_r2": round(avg_r2, 3),
        "frac_r3": round(avg_r3, 3),
        "avg_loops": round(1.0 + avg_r2 + avg_r3, 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m22_v11b_morphloop_mor_7m_50m")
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

    cfg = MorphLoopMoRConfig()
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
    print(f"MILESTONE 22: BReC-v11b ({cfg.name}) @ {args.train_mb:.2f} MB | Total={pc['total']/1e6:.2f}M | ActiveCore={pc['active_core_per_tok']/1e6:.2f}M (vs v11a 9.56M, B0 12.59M)")
    print(f"  Causal MoR (100% -> 50% -> 25%) + Recursion-Wise KV + Depth-2 Global-NoPE + PARCAE + mx.checkpoint")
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
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            r2_tr = 0.5 * (float(f20.item()) + float(f21.item()))
            r3_tr = 0.5 * (float(f30.item()) + float(f31.item()))
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "r2_frac": round(r2_tr, 3), "r3_frac": round(r3_tr, 3),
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
                    f"train_bpb={rec['train_bpb']:.4f} | R2={r2_tr*100:4.1f}% R3={r3_tr*100:4.1f}% | "
                    f"gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print("FINAL 50.33 MB EVAL + ROUTING X-RAY + 2KB/4KB/8KB EXTRAPOLATION + ALGO")
    print("========================================================================================")
    ve_f = eval_mor_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, full_capacity=True)
    vc_f = eval_mor_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, full_capacity=True)
    pc_real = model.count_parameters(avg_r2=vc_f["frac_r2"], avg_r3=vc_f["frac_r3"])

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
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v11b (Causal MoR) vs BReC-v11a, BReC-v10.1, & B0-Muon")
    print("====================================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'ActCor':>6s} | {'FP32GB':>6s} | {'Speed B/s':>10s} | {'Code2K':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 124)
    print(f"  {'B0-Muon: Base-Fair-20M (8L Global)':38s} | {'19.03M':>6s} | {'12.59M':>6s} | {'4.16':>6s} | {'115,341':>10s} | {'1.2286':>7s} | {'—':>7s} | {'1.6887':>7s} | {'7.0%':>6s}")
    print(f"  {'V10.1-Muon: MorphLoop-Ada-v2 (RoPE)':38s} | {'6.66M':>6s} | {'9.26M':>6s} | {'4.01':>6s} | {'116,056':>10s} | {'1.1257':>7s} | {'1.0514':>7s} | {'1.6758':>7s} | {'14.0%':>6s}")
    print(f"  {'V11a-Muon: MorphLoop-NoPE+PARCAE':38s} | {'6.81M':>6s} | {'9.56M':>6s} | {'3.60':>6s} | {'112,847':>10s} | {'1.1120':>7s} | {'0.9423':>7s} | {'1.6747':>7s} | {'9.0%':>6s}")
    print(
        f"  {'V11b-Muon: MorphLoop-MoR (100/50/25)':38s} | {pc_real['total']/1e6:5.2f}M | {pc_real['active_core_per_tok']/1e6:5.2f}M | "
        f"{peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_f['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | "
        f"{ve_f['full_bpb']:7.4f} | {algo_id['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__, "params": pc_real, "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0), "peak_gb_fp32": round(peak_gb, 3),
        "val_edu": ve_f, "val_code": vc_f, "long_context": lc, "algo_id": algo_id, "algo_ood": algo_ood,
    }
    (out_dir / "summary_m22.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
