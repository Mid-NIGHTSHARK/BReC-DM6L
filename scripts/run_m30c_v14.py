"""
Milestone 30C: BReC-v14 Fusion (InfiLoop + FG2-GDN+ + BReC-v13.1 AMP) @ 50.33 MB (~9 min on M4 Max).
  - Exact 6.89M params (1:1 iso-param with B0-Muon-7M!).
  - Uses True FP32-Master AMP + NorMuon + 10/10/80 Prog R=1->2->3 + Gentle Anytime (0.04/0.08).
  - Runs mandatory live-vs-reload checkpoint parity (<0.002 BPB) & benchmarks compiled StaticV14Engine @ 8 KB.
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

from brec.amp_trainer import ResumableTokenLoader, make_cosine_schedules, to_bf16, to_fp32
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Model, StaticV14Engine, make_v14_7m_config
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard
from scripts.run_m29b_v13_18m import target_r_10_10_80
from scripts.run_m30b_v14_lab import make_v14_normuon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m30c_v14_fusion_7m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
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
    cfg = make_v14_7m_config(seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = MorphLoopV14Model(cfg, vb_np)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    eff_b_step = bpt * (seq_len - 1) * args.micro_batch * args.grad_accum
    total_steps = max(20, int(round(args.train_mb * 1_000_000 / eff_b_step)))
    warmup = max(20, int(0.05 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    muon_s, adam_s = make_cosine_schedules(args.peak_lr, args.adam_lr, total_steps, warmup, min_ratio=0.10)
    flt = make_v14_normuon_filter(cfg.vocab_size)
    opt_nm = NorMuon(learning_rate=muon_s, momentum=0.95, beta2=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])
    opt.init(master_params)
    mx.eval(opt.state)

    flat_p = tree_flatten(master_params)
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = n_params - muon_p
    inv_accum = 1.0 / float(args.grad_accum)

    def _compile_grad(n_loops: int):
        vg = nn.value_and_grad(
            model,
            lambda m, x: m.compute_loss_with_anytime(
                x, lens_mx, include_mtp=True, n_loops_override=n_loops,
                use_checkpoint=True, anytime_w1=0.04, anytime_w2=0.08,
            )[:2],
        )
        def micro_fn(x):
            (loss, bpb), grads = vg(model, x)
            return loss, bpb, grads
        return mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])

    def apply_fp32_master(master_p, raw_grads_fp32):
        grads = tree_map(lambda g: g * inv_accum, raw_grads_fp32)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        new_master = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(new_master))
        return new_master, gnorm, opt_nm.learning_rate

    c_apply = mx.compile(apply_fp32_master, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = ResumableTokenLoader(tr, lens_np, seq_len, seed=args.seed)

    cur_r = target_r_10_10_80(0, total_steps)
    c_grad = _compile_grad(cur_r)
    p1_end, p2_end = int(0.10 * total_steps), int(0.20 * total_steps)

    print("============================================================================================")
    print(f"MILESTONE 30C: BReC-v14 FUSION (InfiLoop + FG2-GDN+) @ {args.train_mb:.2f} MB | Total={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M)")
    print("  Dual-Memory (FG2-GDN+ + Depth-2 Global-NoPE) + Streaming InfiLoop + Canon-k4 + V0 + SSMax-Sink + 10/10/80 AMP")
    print(f"  seq_len={seq_len} | steps={total_steps} | phases: R=1 (0..{p1_end-1}) -> R=2 ({p1_end}..{p2_end-1}) -> R=3 ({p2_end}..{total_steps-1})")
    print("============================================================================================")

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        want_r = target_r_10_10_80(step, total_steps)
        if want_r != cur_r:
            cur_r = want_r
            del c_grad
            gc.collect()
            mx.clear_cache()
            c_grad = _compile_grad(cur_r)
            print(f"  [{_ts()}] [PHASE SWITCH] step={step}/{total_steps} ({bytes_seen/1e6:.1f} MB) -> R={cur_r}")

        acc_grads = None
        bpb_sum = 0.0
        for _ in range(args.grad_accum):
            x_mb, b_mb = loader.next_batch(args.micro_batch)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if step == 0 or (step + 1) % 250 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(args.grad_accum)
            lam_v = float(nn.softplus(model.rec.loop_decay_raw.astype(mx.float32))[0].item())
            ssmax_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s.astype(mx.float32))).item())
            print(
                f"  [{_ts()}] v14 (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(cur_lr.item()):.5f} | bpb={tr_bpb:.4f} | lam={lam_v:.3f} SSMax={ssmax_m:.3f} | "
                f"gnorm={float(gn.item()):.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]
    saver = MorphLoopV14Model(cfg, vb_np)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = MorphLoopV14Model(cfg, vb_np)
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
    eng = StaticV14Engine(reloaded, global_cap=4096)
    dec_bench = {}
    for r_m in (2, 3):
        _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=r_m)
        dec_bench[f"R{r_m}"] = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=r_m)

    r43 = depth_c["R4"] - depth_c["R3"]
    pk_s = f"{pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f}"
    print("\n=========================================================================================================================================")
    print("MILESTONE 30C SCORECARD: BReC-v14 FUSION (InfiLoop + FG2-GDN+) vs BReC-v13.1 & M30B SOLO WINNERS @ 50.33 MB (AMP)")
    print("=========================================================================================================================================")
    print(f"  {'Model @ 50.33 MB (AMP, 10/10/80)':34s} | {'Params':>6s} | {'Speed B/s':>9s} | {'RAM':>6s} | {'Code2K':>7s} | {'CodeR2':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s} | {'PK 1K/8K':>9s} | {'R4-R3':>7s}")
    print("  " + "-" * 133)
    print(f"  {'Anchor: BReC-v13.1 (M30A)':34s} | {'6.84M':>6s} | {'89,959':>9s} | {'1.99GB':>6s} | {'1.0979':>7s} | {'1.0997':>7s} | {'0.9037':>7s} | {'1.6537':>7s} | {'13.0%':>6s} | {'3.39/4.10':>9s} | {'+0.0238':>7s}")
    print(f"  {'Lab A: InfiLoop Only (M30B)':34s} | {'6.69M':>6s} | {'92,064':>9s} | {'2.11GB':>6s} | {'1.0937':>7s} | {'1.0974':>7s} | {'0.8989':>7s} | {'1.6536':>7s} | {'12.0%':>6s} | {'3.20/3.56':>9s} | {'+0.0161':>7s}")
    print(f"  {'Lab B: FG2-GDN+ Only (M30B)':34s} | {'7.04M':>6s} | {'87,809':>9s} | {'2.19GB':>6s} | {'1.0795':>7s} | {'1.0855':>7s} | {'0.8803':>7s} | {'1.6455':>7s} | {'15.0%':>6s} | {'2.61/2.75':>9s} | {'+0.0214':>7s}")
    print(
        f"  {'BReC-v14 FUSION (A+B)':34s} | {n_params/1e6:5.2f}M | {avg_bps:9,.0f} | {peak_gb:4.2f}GB | "
        f"{vc_f['full_bpb']:7.4f} | {vc_r2['full_bpb']:7.4f} | {lc['8K']['code']:7.4f} | {ve_f['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {pk_s:>9s} | {r43:+7.4f}"
    )
    print(
        f"\n  M4 Max BF16 StaticV14Engine 8 KB Decode: "
        f"R2={dec_bench['R2']['tok_per_sec']:.1f} tok/s ({dec_bench['R2']['kv_fp16_kb']:.1f} KB) | "
        f"R3={dec_bench['R3']['tok_per_sec']:.1f} tok/s ({dec_bench['R3']['kv_fp16_kb']:.1f} KB)"
    )
    print(f"  Algo ID: {algo_id['by_task']} | Algo OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']}")

    summary = {
        "job": "brec_v14_fusion_7m_50m", "params": n_params, "train_mb": args.train_mb,
        "total_min": round(total_sec / 60.0, 2), "avg_bps": round(avg_bps, 0), "peak_gb": round(peak_gb, 2),
        "live_vs_reload_diff": round(parity_diff, 6),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk,
        "algo_id": algo_id, "algo_ood": algo_ood, "decode_8k": dec_bench,
    }
    (out_dir / "summary_m30c.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
