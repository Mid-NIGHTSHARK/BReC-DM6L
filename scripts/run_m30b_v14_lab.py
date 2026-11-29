"""
Milestone 30B (Stage 1): BReC-v14 4-Way Isolated Innovation Lab @ 50.33 MB (True FP32-Master AMP).
Exact 1:1 single-variable comparison against Stage 0 Anchor (BReC-v13.1, M30A):
  - Lab A (A_infiloop)    : Streaming O(1) Content-Weighted Loop Attention Residuals (InfiLoop)
  - Lab B (B_hybrid_fg2)  : Exact Parallel-Chunked Decoupled Gated Delta Rule (FG2-GDN+) in Prelude
  - Lab C (C_lngram)      : Sparse Top-4 Latent Bigram Conditional Memory (Lngram) in Prelude
  - Lab D (D_cksa_global) : C-KSA 4:1 Salience-Pooled Global Summary Bank + Progressive SWA (32->64->128)
Writes unified report to runs/m30b_v14_lab/V14_LAB_REPORT.md.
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
    make_cosine_schedules,
    to_bf16,
    to_fp32,
)
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params, make_v13_1_7m_config
from brec.morphloop_v14_lab import (
    MorphLoopV14AInfiLoopModel,
    MorphLoopV14BHybridFG2Model,
    MorphLoopV14CLngramModel,
    MorphLoopV14DCKSAModel,
)
from brec.normuon import NorMuon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data
from scripts.run_m26b_v12_1 import eval_v12_1_shard
from scripts.run_m29b_v13_18m import target_r_10_10_80


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def make_v14_normuon_filter(vocab_size: int):
    """Routes strictly 2D hidden matrices (min_dim >= 16, never embeddings/canon/gates/memory banks) to NorMuon."""
    def _is_2d_hidden(path: str, p: Any) -> bool:
        if not isinstance(p, mx.array) or p.ndim != 2:
            return False
        if max(p.shape) >= vocab_size or min(p.shape) < 16:
            return False
        low = path.lower()
        if any(tag in low for tag in ("emb", "canon", "sink", "ssmax", "char_", "fg2_gate", "lngram_", "cksa_")):
            return False
        return True
    return _is_2d_hidden


def build_v14_lab_model(job_key: str, cfg, vb_np: np.ndarray):
    if job_key == "A_infiloop":
        return MorphLoopV14AInfiLoopModel(cfg, vb_np)
    if job_key == "B_hybrid_fg2":
        return MorphLoopV14BHybridFG2Model(cfg, vb_np)
    if job_key == "C_lngram":
        return MorphLoopV14CLngramModel(cfg, vb_np)
    if job_key == "D_cksa_global":
        return MorphLoopV14DCKSAModel(cfg, vb_np, summary_block=4)
    raise ValueError(f"Unknown job_key: {job_key}")


def est_8k_kv_kb(job_key: str, cfg, active_tokens: int = 2800) -> float:
    n_kv = cfg.n_kv_heads
    d_head = cfg.d_model // cfg.n_heads
    ring_bytes = (5 * cfg.swa_window) * 2 * n_kv * d_head * 2
    g_slots = (1 + active_tokens // 4) if job_key == "D_cksa_global" else (1 + active_tokens)
    glb_bytes = g_slots * 2 * n_kv * d_head * 2
    canon_bytes = 16 * 3 * cfg.d_model * 2
    extra = 8192 if job_key == "B_hybrid_fg2" else (768 if job_key == "C_lngram" else 0)
    return round((ring_bytes + glb_bytes + canon_bytes + extra) / 1024.0, 1)


def run_v14_lab_job(job_key: str, title: str, data_dir: Path, out_dir: Path, train_mb: float = 50.33, seed: int = 42) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_key} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = make_v13_1_7m_config(seq_len=seq_len)
    cfg.name = f"brec-v14-{job_key}"
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = build_v14_lab_model(job_key, cfg, vb_np)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(20, int(0.05 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    muon_s, adam_s = make_cosine_schedules(2.0e-3, 1.2e-3, total_steps, warmup, min_ratio=0.10)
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

    inv_accum = 1.0 / float(grad_accum)

    def _compile_grad(n_loops: int, swa_w: int):
        if job_key == "D_cksa_global":
            vg = nn.value_and_grad(
                model,
                lambda m, x: m.compute_loss_with_anytime(
                    x, lens_mx, include_mtp=True, n_loops_override=n_loops, use_checkpoint=True,
                    anytime_w1=0.04, anytime_w2=0.08, swa_window_override=swa_w,
                )[:2],
            )
        else:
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
    loader = ResumableTokenLoader(tr, lens_np, seq_len, seed=seed)

    def _swa_for_r(r_v: int) -> int:
        if job_key != "D_cksa_global":
            return cfg.swa_window
        return 32 if r_v == 1 else (64 if r_v == 2 else 128)

    cur_r = target_r_10_10_80(0, total_steps)
    cur_w = _swa_for_r(cur_r)
    c_grad = _compile_grad(cur_r, cur_w)

    print(f"\n[{_ts()}] === START {job_key}: {title} | Params={n_params/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) | steps={total_steps} ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()

    for step in range(total_steps):
        want_r = target_r_10_10_80(step, total_steps)
        if want_r != cur_r:
            cur_r = want_r
            cur_w = _swa_for_r(cur_r)
            del c_grad
            gc.collect()
            mx.clear_cache()
            c_grad = _compile_grad(cur_r, cur_w)
            print(f"  [{_ts()}] [PHASE SWITCH] step={step}/{total_steps} ({bytes_seen/1e6:.1f} MB) -> R={cur_r} (W={cur_w})")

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

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(grad_accum)
            print(
                f"  [{_ts()}] {job_key} (R={cur_r},W={cur_w}) step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                f"lr={float(cur_lr.item()):.5f} | bpb={tr_bpb:.4f} | gnorm={float(gn.item()):.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)

    # Mandatory live-vs-reload parity check
    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]
    saver = build_v14_lab_model(job_key, cfg, vb_np)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = build_v14_lab_model(job_key, cfg, vb_np)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=3)["bpb_64_seqs"]
    assert abs(live_c64 - reload_c64) < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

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

    summary = {
        "job": job_key, "title": title, "params": n_params, "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 2), "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "est_8k_kv_kb": est_8k_kv_kb(job_key, cfg),
        "live_vs_reload_diff": round(abs(live_c64 - reload_c64), 6),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE {job_key}: Time={total_sec/60:.2f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"KV8K~{summary['est_8k_kv_kb']:.0f}KB | Code2K={vc_f['full_bpb']:.4f} (R2={vc_r2['full_bpb']:.4f}) | "
        f"Code8K={lc['8K']['code']:.4f} | Edu2K={ve_f['full_bpb']:.4f} | AlgoID={algo_id['exact_match']*100:.1f}% "
        f"(OOD={algo_ood['exact_match']*100:.1f}%) | PK 1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} | "
        f"R4-R3={depth_c['R4']-depth_c['R3']:+.4f}"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply
    gc.collect()
    mx.clear_cache()
    return summary


def write_v14_report(out_root: Path):
    jobs = [
        ("A_infiloop", "Lab A: InfiLoop Streaming Loop Attn"),
        ("B_hybrid_fg2", "Lab B: Hybrid FG2-GDN+ Delta State"),
        ("C_lngram", "Lab C: Lngram Top-4 Latent Memory"),
        ("D_cksa_global", "Lab D: C-KSA 4:1 Summary + Prog SWA"),
    ]
    lines = [
        "# Milestone 30B (Stage 1) — BReC-v14 4-Way Isolated Innovation Lab @ 50.33 MB (AMP)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Single-Variable Isolation vs BReC-v13.1 Anchor)*",
        "",
        "| Variant @ 50.33 MB (AMP, 10/10/80) | Params | Time | Speed B/s | RAM | KV @ 8K | Code 2K | Code R2 | Code 8K | Edu 2K | Algo ID / OOD | PK 1K/8K | R4-R3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| **Anchor: BReC-v13.1 (M30A)** | 6.84M | 9.3m | 89,959 | 1.99 GB | 1,260 KB | **1.0979** | 1.0997 | **0.9037** | **1.6537** | 13.0% / 10.0% | 3.39 / 4.10 | +0.0238 |",
    ]
    for key, label in jobs:
        p = out_root / key / "summary.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lc = r["long_context"]
        pk = r["passkey"]
        dc = r["depth_code64"]
        r43 = dc["R4"] - dc["R3"]
        pk_s = f"{pk['1K']['ans_bpb']:.2f} / {pk['8K']['ans_bpb']:.2f}"
        algo_s = f"{r['algo_id']['exact_match']*100:.1f}% / {r['algo_ood']['exact_match']*100:.1f}%"
        lines.append(
            f"| **{label}** | {r['params']/1e6:.2f}M | {r['total_min']:.1f}m | {r['avg_bps']:,.0f} | "
            f"{r['peak_gb']:.2f} GB | {r['est_8k_kv_kb']:,.0f} KB | **{r['code_full']:.4f}** | {r['code_r2_full']:.4f} | "
            f"**{lc['8K']['code']:.4f}** | **{r['edu_full']:.4f}** | {algo_s} | {pk_s} | {r43:+.4f} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "V14_LAB_REPORT.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m30b_v14_lab")
    p.add_argument("--train-mb", type=float, default=50.33)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    jobs = [
        ("A_infiloop", "Streaming O(1) Content-Weighted Loop Attention Residuals (InfiLoop)"),
        ("B_hybrid_fg2", "Exact Parallel-Chunked Decoupled Gated Delta Rule (FG2-GDN+)"),
        ("C_lngram", "Sparse Top-4 Latent Bigram Conditional Memory (Lngram)"),
        ("D_cksa_global", "C-KSA 4:1 Salience-Pooled Global Summary Bank + Progressive SWA"),
    ]
    for key, title in jobs:
        run_v14_lab_job(key, title, data_dir, out_root / key, train_mb=args.train_mb)
    write_v14_report(out_root)


if __name__ == "__main__":
    main()
