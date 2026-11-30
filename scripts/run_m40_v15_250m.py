"""
Milestone 40: Production BReC-v15-7M (7.09M) Official 251.66 MB Promotion Showdown (~45 min).
  - Architecture: Dual-Memory (Zero-6D Uniform KDA-FG2 + Scalar beta_v + Depth-2 Global-NoPE SSMax-Sink)
                  + PARCAE(1/R) + Canon-k4 + V0 Value Residuals + 16B Full-Rank CharHead-8k + 1-D scalars.
  - Training:     True FP32-Master + BF16-Compute Resumable AMP + NorMuon + 10/10/80 Prog R=1->2->3
                  + Gentle 1-Seq Anytime CE (0.04/0.08). 100% matched schedule to M32 (BReC-v14-7M).
  - Writes runs/m25_overnight/GRAND_SHOWDOWN_M40.md alongside all symmetric 7M/16M/19M/18M models.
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

from brec.amp_trainer import (
    ResumableTokenLoader,
    load_resumable_checkpoint,
    make_cosine_schedules,
    save_resumable_checkpoint,
    to_bf16,
    to_fp32,
)
from brec.brec_v15 import BReCV15Model, StaticBReCV15Engine, make_v15_7m_config
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard
from scripts.run_m29b_v13_18m import target_r_10_10_80
from scripts.run_m36_v15_r4_lab import make_m36_normuon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_v15_250m_job(
    data_dir: Path, out_dir: Path, train_mb: float = 251.66, seed: int = 42, save_every: int = 1500, resume: bool = False
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP brec_v15_7m_250m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = make_v15_7m_config(seq_len=seq_len)
    cfg.name = "brec-v15-7m-250m"
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = BReCV15Model(cfg, vb_np)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    muon_s, adam_s = make_cosine_schedules(2.0e-3, 1.2e-3, total_steps, warmup, min_ratio=0.05)
    flt = make_m36_normuon_filter(cfg.vocab_size)
    opt_nm = NorMuon(learning_rate=muon_s, momentum=0.95, beta2=0.95, weight_decay=0.08, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])
    opt.init(master_params)
    mx.eval(opt.state)

    loader = ResumableTokenLoader(tr, lens_np, seq_len, seed=seed)
    start_step = 0
    bytes_seen = 0
    if resume and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, _ = load_resumable_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        print(f"[{_ts()}] RESUMED brec_v15_7m_250m from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    flat_p = tree_flatten(master_params)
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = n_params - muon_p
    inv_accum = 1.0 / float(grad_accum)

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
    cur_r = target_r_10_10_80(start_step, total_steps)
    c_grad = _compile_grad(cur_r)

    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    mid_step = min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step)))
    milestones = {gate_step: "50mb_gate", mid_step: "125mb", total_steps - 1: "final"}
    p1_end, p2_end = int(0.10 * total_steps), int(0.20 * total_steps)

    print(f"\n[{_ts()}] === START brec_v15_7m_250m (DUAL-MEMORY PARCAE + ZERO-6D KDA-FG2 AMP) | Total={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) ===")
    print("  Zero-6D Uniform KDA-FG2 (128 Ch-Decay + Scalar beta_v) + Depth-2 Global-NoPE SSMax-Sink + PARCAE(1/R) + Canon-k4 + V0 + 16B CharHead")
    print(f"  seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB) | 10/10/80: R=1 (0..{p1_end-1}) -> R=2 ({p1_end}..{p2_end-1}) -> R=3 ({p2_end}..{total_steps-1})")

    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    if start_step == 0:
        metrics_path.write_text("")

    for step in range(start_step, total_steps):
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
        for _ in range(grad_accum):
            x_mb, b_mb = loader.next_batch(micro_b)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
            save_resumable_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader)

        if step == start_step or (step + 1) % 750 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(grad_accum)
            ca_v = float(model.char_alpha.astype(mx.float32)[0].item())
            ss_v = float(model.rec.step_scale.astype(mx.float32)[0].item())
            ssmax_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s.astype(mx.float32))).item())
            rec = {
                "step": step, "r_phase": cur_r, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ca": round(ca_v, 3), "ss": round(ss_v, 3),
                "ssmax_mean": round(ssmax_m, 3), "grad_norm": round(float(gn.item()), 4),
                "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=cur_r)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, max_seqs=64, n_loops_override=cur_r)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] v15_7m (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca_v:.3f} ss={ss_v:.3f} SSMax={ssmax_m:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.45:
                    raise RuntimeError(f"v15_7m FAILED 50 MB gate: Code64={c64:.4f} > 1.45!")
            else:
                print(
                    f"  [{_ts()}] v15_7m (R={cur_r}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | ca={ca_v:.3f} ss={ss_v:.3f} SSMax={ssmax_m:.3f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    # Mandatory live-vs-reload checkpoint parity check
    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]
    saver = BReCV15Model(cfg, vb_np)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = BReCV15Model(cfg, vb_np)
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
    ve_r2 = eval_v12_1_shard(reloaded, ve, lens_mx, seq_len, n_loops_override=2)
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
    eng = StaticBReCV15Engine(reloaded, global_cap=4096)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=3)
    st_r3 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=3)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=2)
    st_r2 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=2)

    summary = {
        "job": "brec_v15_7m_250m", "params": n_params, "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 1), "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.char_alpha.astype(mx.float32)[0].item()), 5),
        "step_scale": round(float(reloaded.rec.step_scale.astype(mx.float32)[0].item()), 5),
        "ssmax_mean": round(float(mx.mean(nn.softplus(reloaded.rec.loop_global.ssmax_s.astype(mx.float32))).item()), 4),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"],
        "edu_full": ve_f["full_bpb"], "edu_r2_full": ve_r2["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_r3["kv_fp16_kb"], "r3_8k_tps": st_r3["tok_per_sec"], "r3_8k_bps": st_r3["decode_bytes_per_sec"],
        "r2_8k_tps": st_r2["tok_per_sec"], "r2_8k_bps": st_r2["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE brec_v15_7m_250m: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"Code2K={vc_f['full_bpb']:.4f} (R2={vc_r2['full_bpb']:.4f}) | Code4K={lc['4K']['code']:.4f} | Code8K={lc['8K']['code']:.4f} | "
        f"Edu2K={ve_f['full_bpb']:.4f} | AlgoID={algo_id['exact_match']*100:.1f}% (OOD={algo_ood['exact_match']*100:.1f}%) | "
        f"PK 1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} | R2={st_r2['tok_per_sec']:.0f} / R3={st_r3['tok_per_sec']:.0f} tok/s ({st_r3['kv_fp16_kb']:.0f} KB)"
    )
    print(f"  Algo ID: {algo_id['by_task']} | Algo OOD: {algo_ood['by_task']} | Depth R1..R4: {depth_c}")
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m40_report(out_root: Path):
    entries = [
        ("B0-Muon-7M (mc8k_v3, 1:1 Iso-Param)", out_root / "6_b0_muon_7m_mc8k_250m" / "summary.json"),
        ("BReC-v12.1-7M (SSMax-Sink, FP32)", out_root / "7_v12_1_7m_250m" / "summary.json"),
        ("BReC-v13-7M (Canon+V0+NorMuon, FP32)", out_root / "8_v13_7m_250m" / "summary.json"),
        ("BReC-v14-7M (PARCAE+FG2-GDN+, AMP)", out_root / "10_v14_7m_250m" / "summary.json"),
        ("BReC-v15-7M (PARCAE+KDA-FG2, AMP)", out_root / "11_v15_7m_250m" / "summary.json"),
        ("B0-Muon-mc8k (15.88M, 2.26x Larger)", out_root / "2b_b0_muon_mc8k_250m_fixed" / "summary.json"),
        ("B0-Muon-16k (19.03M, 2.70x Larger)", out_root / "1b_b0_muon_16k_250m_fixed" / "summary.json"),
        ("BReC-v13-18M (503 MB Flagship Ref)", out_root / "9_v13_18m_500m" / "summary.json"),
    ]
    lines = [
        "# Milestone 40 — BReC-v15-7M Official 251.66 MB Grand Showdown Report",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Dual-Memory PARCAE + Zero-6D KDA-FG2 True FP32-Master AMP)*",
        "",
        "| Model @ 251.66 MB (Identical Schedule & Data) | Data | Params | RAM | Speed B/s | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K/8K BPB |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, p in entries:
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc, pk, aid, aod = r.get("long_context", {}), r.get("passkey", {}), r.get("algo_id", {}), r.get("algo_ood", {})
        pk_s = f"{pk.get('1K', {}).get('ans_bpb', 0.0):.2f} / {pk.get('8K', {}).get('ans_bpb', 0.0):.2f}"
        lines.append(
            f"| **{label}** | {r['train_mb']:.0f} MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | "
            f"{r.get('avg_bps', 0.0):,.0f} | {r.get('kv_8k_kb', 0.0):,.0f} KB | **{r['code_full']:.4f}** | "
            f"{lc.get('4K', {}).get('code', 0.0):.4f} | **{lc.get('8K', {}).get('code', 0.0):.4f}** | "
            f"{r['edu_full']:.4f} | **{aid.get('exact_match', 0.0)*100:.1f}%** | "
            f"{aod.get('exact_match', 0.0)*100:.1f}% | {pk_s} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "GRAND_SHOWDOWN_M40.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=251.66)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    run_v15_250m_job(data_dir, out_root / "11_v15_7m_250m", train_mb=args.train_mb, resume=args.resume)
    write_m40_report(out_root)


if __name__ == "__main__":
    main()
