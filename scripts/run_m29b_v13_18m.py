"""
Milestone 29B: BReC-v13-18M Flagship (True FP32-Master + BF16-Compute AMP) @ 503.32 MB (~1.5-1.8 hrs on M4 Max).
  - Architecture: d=640, n_heads=10, n_kv_heads=4 (256-dim Global-NoPE KV), d_ffn=1920 (~18.4M params).
                  Canon-k4 + V0 Value Residual + Hoisted SSMax-Sink + 16B CharHead-8k + 1/R PARCAE.
  - Precision:    True FP32-Master Weights + FP32 NorMuon/AdamW States + BF16 Forward/Backward Compute
                  (eliminates Job 5's pure-BF16 rounding stall while cutting activation memory & wall-clock time).
  - Curriculum:   10% R=1 -> 10% R=2 -> 80% R=3 + Gentle 1-Seq Anytime CE (0.04 / 0.08, zero halt_head).
  - Saves full-precision FP32 checkpoint (ready for Chatbot SFT v3) & benchmarks BF16 StaticV13Engine @ 8 KB.
"""
import argparse
import gc
import json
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
from brec.morphloop_v13 import StaticV13Engine, make_v13_18m_config
from brec.morphloop_v13_anytime import MorphLoopV13AnytimeModel
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader
from scripts.run_m25_overnight import _make_schedules, eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard, make_v12_1_muon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def to_bf16(tree):
    return tree_map(lambda a: a.astype(mx.bfloat16) if isinstance(a, mx.array) and a.dtype == mx.float32 else a, tree)


def to_fp32(tree):
    return tree_map(lambda a: a.astype(mx.float32) if isinstance(a, mx.array) and a.dtype == mx.bfloat16 else a, tree)


def target_r_10_10_80(step: int, total_steps: int) -> int:
    p1 = int(0.10 * total_steps)
    p2 = int(0.20 * total_steps)
    return 1 if step < p1 else (2 if step < p2 else 3)


def build_fp32_master_amp_trainer(
    model: MorphLoopV13AnytimeModel,
    lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    grad_accum: int = 4,
    min_ratio: float = 0.05,
    weight_decay: float = 0.08,
):
    """
    Sets up True FP32-Master + BF16-Compute AMP:
      - master_params & NorMuon/AdamW states live strictly in mx.float32.
      - model compute weights live in mx.bfloat16 for fast Metal matmuls & low activation RAM.
    """
    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)

    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    muon_s, adam_s = _make_schedules(peak_lr, adam_lr, total_steps, warmup_steps, min_ratio)
    flt = make_v12_1_muon_filter(model.cfg.vocab_size)
    opt_nm = NorMuon(learning_rate=muon_s, momentum=0.95, beta2=0.95, weight_decay=weight_decay, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])
    opt.init(master_params)
    mx.eval(opt.state)

    inv_accum = 1.0 / float(grad_accum)

    def compile_grad_for_r(n_loops: int):
        vg = nn.value_and_grad(
            model,
            lambda m, x: m.compute_loss_with_anytime(
                x, lens_mx, include_mtp=True, n_loops_override=n_loops, use_checkpoint=True,
                anytime_w1=0.04, anytime_w2=0.08,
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
    return master_params, opt, compile_grad_for_r, c_apply, flt


def run_v13_18m_job(data_dir: Path, out_dir: Path, train_mb: float = 503.32, seed: int = 42) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP brec_v13_18m_500m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = make_v13_18m_config(seq_len=seq_len)
    cfg.n_kv_heads = 5  # 2:1 GQA (10 % 5 == 0), keeps optimal d_head=64 & 320-dim Global-NoPE KV
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = MorphLoopV13AnytimeModel(cfg, vb_np)
    mx.eval(model.parameters())

    micro_b = 4
    grad_accum = 4  # Effective batch = 16 seqs (~31.7 KB/step, exact parity with 7M & Job 5!)
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))

    master_params, opt, compile_grad_for_r, c_apply, flt = build_fp32_master_amp_trainer(
        model, lens_mx, peak_lr=1.6e-3, adam_lr=1.0e-3,
        total_steps=total_steps, warmup_steps=warmup, grad_accum=grad_accum,
        min_ratio=0.05, weight_decay=0.08,
    )

    flat_p = tree_flatten(master_params)
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = n_params - muon_p
    bad = [k for k, v in flat_p if flt(k, v) and (max(v.shape) >= cfg.vocab_size or "emb" in k or "canon" in k or "sink" in k)]
    assert not bad, f"Parameter leaked into NorMuon: {bad}"

    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)
    cur_r = target_r_10_10_80(0, total_steps)
    c_grad = compile_grad_for_r(cur_r)

    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    m250_step = min(total_steps - 1, int(round(251.66 * 1_000_000 / eff_b_step)))
    milestones = {gate_step: "50mb_gate", m250_step: "250mb", total_steps - 1: "final"}

    p1_end = int(0.10 * total_steps)
    p2_end = int(0.20 * total_steps)
    print(f"\n[{_ts()}] === START brec_v13_18m_500m (TRUE FP32-MASTER AMP) | Total={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) ===")
    print(f"  d=640, n_kv_heads=5 (320-dim Global-NoPE) + Canon-k4 + V0 + SSMax-Sink + 16B CharHead + 1/R + Anytime(0.04/0.08)")
    print(f"  seq_len={seq_len} | eff_batch={eff_b_step/1024:.1f} KB/step (B={micro_b}x{grad_accum}) | steps={total_steps} ({train_mb:.2f} MB)")
    print(f"  Progressive Curriculum (10/10/80): R=1 (0..{p1_end-1}) -> R=2 ({p1_end}..{p2_end-1}) -> R=3 ({p2_end}..{total_steps-1})")

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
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
        for _ in range(grad_accum):
            x_mb, b_mb = loader.next_batch(micro_b)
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

        if step == 0 or (step + 1) % 1000 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(grad_accum)
            ss_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s.astype(mx.float32))).item())
            rec = {
                "step": step, "r_phase": cur_r, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ssmax_mean": round(ss_m, 3),
                "grad_norm": round(float(gn.item()), 4), "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, batch_size=4, max_seqs=64, n_loops_override=cur_r)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, batch_size=4, max_seqs=64, n_loops_override=cur_r)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] v13_18m (R={cur_r}) step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | SSMax={ss_m:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.45:
                    raise RuntimeError(f"v13_18m FAILED 50 MB gate: Code64={c64:.4f} > 1.45!")
                if tag == "250mb":
                    # Mid-run FP32 safety checkpoint
                    model.set_dtype(mx.float32)
                    model.update(master_params)
                    mx.eval(model.parameters())
                    model.save_weights(str(out_dir / "model_250mb.safetensors"))
                    model.set_dtype(mx.bfloat16)
                    model.update(to_bf16(master_params))
                    mx.eval(model.parameters())
            else:
                print(
                    f"  [{_ts()}] v13_18m (R={cur_r}) step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | SSMax={ss_m:.3f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    # Save exact full-precision FP32 master weights for downstream SFT v3!
    model.set_dtype(mx.float32)
    model.update(master_params)
    mx.eval(model.parameters())
    model.save_weights(str(out_dir / "model.safetensors"))

    # Evaluate in BF16 (matching production inference precision)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    ve_f = eval_v12_1_shard(model, ve, lens_mx, seq_len, batch_size=4, n_loops_override=3)
    vc_f = eval_v12_1_shard(model, vc, lens_mx, seq_len, batch_size=4, n_loops_override=3)
    vc_r2 = eval_v12_1_shard(model, vc, lens_mx, seq_len, batch_size=4, n_loops_override=2)
    ve_r2 = eval_v12_1_shard(model, ve, lens_mx, seq_len, batch_size=4, n_loops_override=2)
    depth_c = {f"R{r}": eval_v12_1_shard(model, vc, lens_mx, seq_len, batch_size=4, max_seqs=64, n_loops_override=r)["full_bpb"] for r in (1, 2, 3, 4)}
    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 4, 32), ("4K", 2, 2, 16), ("8K", 4, 1, 8)]:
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
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=3)
    st_r3 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=3)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=2)
    st_r2 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=2)

    summary = {
        "job": "brec_v13_18m_500m", "params": n_params, "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 1), "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "ssmax_mean": round(float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s.astype(mx.float32))).item()), 4),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"],
        "edu_full": ve_f["full_bpb"], "edu_r2_full": ve_r2["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_r3["kv_fp16_kb"], "r3_8k_tps": st_r3["tok_per_sec"], "r3_8k_bps": st_r3["decode_bytes_per_sec"],
        "r2_8k_tps": st_r2["tok_per_sec"], "r2_8k_bps": st_r2["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE brec_v13_18m_500m: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"Code2K={vc_f['full_bpb']:.4f} (R2={vc_r2['full_bpb']:.4f}) | Code4K={lc['4K']['code']:.4f} | Code8K={lc['8K']['code']:.4f} | "
        f"Edu2K={ve_f['full_bpb']:.4f} | AlgoID={algo_id['exact_match']*100:.1f}% (OOD={algo_ood['exact_match']*100:.1f}%) | "
        f"PK 1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} | R2={st_r2['tok_per_sec']:.0f} / R3={st_r3['tok_per_sec']:.0f} tok/s"
    )
    print(f"  Algo ID Breakdown: {algo_id['by_task']} | Algo OOD Breakdown: {algo_ood['by_task']} | Depth Code64 R1..R4: {depth_c}")
    del model, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m29b_report(out_root: Path):
    entries = [
        ("B0-Muon-7M (mc8k_v3, 1:1 Iso-Param)", out_root / "6_b0_muon_7m_mc8k_250m" / "summary.json"),
        ("BReC-v12.1-7M (SSMax-Sink, FP32)", out_root / "7_v12_1_7m_250m" / "summary.json"),
        ("BReC-v13-7M (Canon+V0+NorMuon+ProgR)", out_root / "8_v13_7m_250m" / "summary.json"),
        ("B0-Muon-mc8k (15.88M, 2.3x Larger)", out_root / "2b_b0_muon_mc8k_250m_fixed" / "summary.json"),
        ("B0-Muon-16k (19.03M, 2.8x Larger)", out_root / "1b_b0_muon_16k_250m_fixed" / "summary.json"),
        ("BReC-v11-Final-18M (Pure BF16, 503 MB)", out_root / "5_v11_final_18m_500m" / "summary.json"),
        ("BReC-v13-18M (FP32-Master AMP, 503 MB)", out_root / "9_v13_18m_500m" / "summary.json"),
    ]
    lines = [
        "# Milestone 29B — BReC-v13-18M Flagship Grand Showdown Report",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — True FP32-Master + BF16-Compute AMP)*",
        "",
        "| Model | Data | Params | RAM | Speed B/s | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K/8K BPB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, p in entries:
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc = r.get("long_context", {})
        pk = r.get("passkey", {})
        aid = r.get("algo_id", {})
        aod = r.get("algo_ood", {})
        pk_s = f"{pk.get('1K', {}).get('ans_bpb', 0.0):.2f} / {pk.get('8K', {}).get('ans_bpb', 0.0):.2f}"
        lines.append(
            f"| **{label}** | {r['train_mb']:.0f} MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | "
            f"{r.get('avg_bps', 0.0):,.0f} | {r.get('kv_8k_kb', 0.0):,.0f} KB | **{r['code_full']:.4f}** | "
            f"{lc.get('4K', {}).get('code', 0.0):.4f} | **{lc.get('8K', {}).get('code', 0.0):.4f}** | "
            f"{r['edu_full']:.4f} | **{aid.get('exact_match', 0.0)*100:.1f}%** | "
            f"{aod.get('exact_match', 0.0)*100:.1f}% | {pk_s} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "GRAND_SHOWDOWN_M29B.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=503.32)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    run_v13_18m_job(data_dir, out_root / "9_v13_18m_500m", train_mb=args.train_mb)
    write_m29b_report(out_root)


if __name__ == "__main__":
    main()
