"""
Milestone 47B — Airtight 1:1 Iso-Param Dense Llama-Style Control: B0-Standard-18M (~18.65M) @ 503.32 MB.
Matches BReC-DM6L-18M on EVERY confounder:
  - Identical tokenizer & data: mc8k_v3 + data/mix_500mb (503.32 MB, ShuffledEpochTokenLoader seed=42)
  - Identical trainer: True FP32-Master + BF16-Compute AMP v2 + NorMuon + 3-Way wd=0.0 + Soft-MTP (K=1)
  - Identical LR schedule: peak_lr=1.8e-3, adam_lr=1.1e-3, min_ratio=0.05, warmup=2.5%
  - Identical eval_v2 suite: matched 512 KB 2K/4K/8K, 0-leak eval_algo_id_clean_500m.json,
    48-trial passkey_v2, and compiled sync-free BF16 StaticDenseB0Engine 8 KB decode benchmark.
Updates runs/m25_overnight/M47_18M_FLAGSHIP.md with the complete 1:1 18M Showdown table.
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

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
    summarize_optimizer_partition,
)
from brec.eval_v2 import (
    StaticDenseB0Engine,
    _eval_shard_bpb,
    bench_compiled_decode_v2,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
)
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m47_dm6l_18m_500m import build_zero_leak_500m_algo_id, load_500mb_mc8k_data


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def make_b0_18m_config(
    vocab_size: int = 8192,
    seq_len: int = 4096,
    target_params: int = 18_654_203,
) -> DenseB0RefConfig:
    """
    Finds exact SwiGLU d_ffn (multiple of 32) for an 8-layer d=512, 8h/4kv (d_head=64)
    standard RoPE+GQA+SwiGLU DenseB0MuonRef to match BReC-DM6L-18M (18.65M) 1:1.
    """
    best_cfg, best_err = None, 10**12
    for ffn in range(512, 1793, 32):
        cfg = DenseB0RefConfig(
            name="b0-standard-18m-mc8k",
            vocab_size=vocab_size,
            d_model=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=4,
            d_ffn=ffn,
            seq_len=seq_len,
            rope_theta=10000.0,
            mtp_heads=1,
            mtp_weight=0.5,
        )
        n_p = sum(v.size for _, v in tree_flatten(DenseB0MuonRef(cfg).parameters()))
        err = abs(n_p - target_params)
        if err < best_err:
            best_err = err
            best_cfg = cfg
    return best_cfg


def run_m47b_b0_18m_job(
    dir_500: Path,
    dir_250: Path,
    out_dir: Path,
    clean_algo_path: Path,
    train_mb: float = 503.32,
    seed: int = 42,
    save_every: int = 2500,
    resume: bool = True,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP b0_standard_18m_500m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, lens_np = load_500mb_mc8k_data(dir_500, dir_250)
    train_seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = make_b0_18m_config(vocab_size=tok.get_vocab_size(), seq_len=max(4096, train_seq_len * 4))
    model = DenseB0MuonRef(cfg)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (train_seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(100, int(0.025 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    opt, opt_nm, is_nm, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=1.8e-3, adam_lr=1.1e-3,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.08, adam_wd=0.10,
    )
    opt.init(master_params)
    mx.eval(opt.state)

    # Strict zero embedding leak assertion
    emb_leaks = [k for k, v in tree_flatten(master_params) if is_nm(k, v) and ("emb" in k.lower() or max(v.shape) >= cfg.vocab_size)]
    assert not emb_leaks, f"BUG: Embedding leaked into NorMuon: {emb_leaks}"

    loader = ShuffledEpochTokenLoader(tr, lens_np, train_seq_len, seed=seed)
    start_step, bytes_seen = 0, 0
    if resume and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, _ = load_v2_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        print(f"[{_ts()}] RESUMED b0_standard_18m_500m from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True)[:2],
    )
    def micro_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads
    def apply_fp32_master(master_p, raw_grads_fp32):
        grads = tree_map(lambda g: g * inv_accum, raw_grads_fp32)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        new_master = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(new_master))
        return new_master, gnorm, opt_nm.learning_rate

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_fp32_master, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    milestones = {
        min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step))): "125mb",
        min(total_steps - 1, int(round(251.66 * 1_000_000 / eff_b_step))): "250mb",
        min(total_steps - 1, int(round(375.0 * 1_000_000 / eff_b_step))): "375mb",
        total_steps - 1: "final",
    }

    print(
        f"\n[{_ts()}] === START b0_standard_18m_500m (8L Dense RoPE+GQA+SwiGLU Control, d=512 d_ffn={cfg.d_ffn}) | "
        f"Total={part['total']/1e6:.2f}M (NorMuon={part['normuon']/1e6:.2f}M | AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}) ==="
    )
    print(f"  Identical AMP v2 + NorMuon + 3-Way wd=0.0 + 100% Epoch Packing on mix_500mb | seq_len={train_seq_len} | steps={total_steps} ({train_mb:.2f} MB)")

    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    session_bytes = 0
    metrics_path = out_dir / "metrics.jsonl"
    if start_step == 0:
        metrics_path.write_text("")

    for step in range(start_step, total_steps):
        acc_grads = None
        bpb_sum = 0.0
        for _ in range(grad_accum):
            x_mb, b_mb = loader.next_batch(micro_b)
            l_mb, bp_mb, g_mb = c_grad(x_mb)
            mx.eval(l_mb, bp_mb, g_mb)
            bytes_seen += b_mb
            session_bytes += b_mb
            bpb_sum += float(bp_mb.item())
            acc_grads = to_fp32(g_mb) if acc_grads is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_grads, g_mb)
            mx.eval(acc_grads)

        master_params, gn, cur_lr = c_apply(master_params, acc_grads)
        mx.eval(master_params, model.state, opt.state, gn, cur_lr)

        if save_every > 0 and (step + 1) % save_every == 0 and (step + 1) < total_steps:
            save_v2_checkpoint(resume_dir, step, bytes_seen, master_params, opt, loader)

        if step == start_step or (step + 1) % 1000 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = session_bytes / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = bpb_sum / float(grad_accum)
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "grad_norm": round(float(gn.item()), 4),
                "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = _eval_shard_bpb(model, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
                e64 = _eval_shard_bpb(model, ve, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:6s}] b0_18m step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            else:
                print(
                    f"  [{_ts()}] b0_18m step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = session_bytes / max(1e-6, total_sec)

    live_c64 = _eval_shard_bpb(model, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
    saver = DenseB0MuonRef(cfg)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded = DenseB0MuonRef(cfg)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = _eval_shard_bpb(reloaded, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    eng = StaticDenseB0Engine(reloaded, global_cap=4096)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    decode_v2 = {"bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)}

    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=train_seq_len, n_8k_seqs=64, n_loops_override=1)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    algo_clean_500 = eval_algo_v2(reloaded, tok, clean_algo_path, max_samples=200)
    algo_clean_250 = eval_algo_v2(reloaded, tok, dir_250 / "eval_algo_id_clean.json", max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, dir_250 / "eval_algo_ood.json", max_samples=200)

    summary = {
        "job": "b0_standard_18m_500m", "label": f"B0-Standard-18M (8L Dense RoPE+SwiGLU, d_ffn={cfg.d_ffn})",
        "d_ffn": cfg.d_ffn, "params": part["total"], "partition": {k: v for k, v in part.items() if k != "nowd_keys"},
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "long_context": lc, "passkey_v2": pk,
        "algo_id_clean_500m": algo_clean_500, "algo_id_clean_250m": algo_clean_250, "algo_ood": algo_ood,
        "decode_v2": decode_v2,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    ms = lc["matched_slice"]
    d = decode_v2["bf16_static"]
    print(
        f"[{_ts()}] DONE b0_standard_18m_500m: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"CodeFull={lc['code_2k_full']:.4f} | 512KB Code 2K->8K={ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} | "
        f"EduFull={lc['edu_2k_full']:.4f} | CleanAlgo500M={algo_clean_500['exact_match']*100:.1f}% {algo_clean_500['by_task']} | "
        f"OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']} | "
        f"Decode={d['tok_per_sec']:.0f} tok/s ({d['kv_fp16_kb']:.0f} KB, {d['prefill_ms']:.1f}ms)"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m47_full_showdown_report(out_root: Path):
    p_9 = out_root / "18_brec_dm6l_9m_250m" / "summary.json"
    p_v13 = out_root / "9_v13_18m_500m" / "summary.json"
    p_b0 = out_root / "23_b0_standard_18m_500m" / "summary.json"
    p_18 = out_root / "22_brec_dm6l_18m_500m" / "summary.json"

    lines = [
        "# Milestone 47 — Complete 1:1 `18M` (`503.32 MB`) Flagship Showdown (Calibrated `eval_v2`)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + 100% Epoch Packing + Zero-Leak 500M Algo)*",
        "",
        "| Flagship Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if p_9.exists():
        r = json.loads(p_9.read_text())
        lc, ac, ao, pk, d = r["long_context"], r["algo_id_clean"], r["algo_ood"], r["passkey_v2"], r["decode_v2"]["bf16_static"]
        ms = lc["matched_slice"]
        lines.append(
            f"| **BReC-DM6L-9M (`v0.15.0`)** | 252 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{d['kv_fp16_kb']:.0f} KB | **{lc['code_2k_full']:.4f}** | {ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} ({lc['code_delta_8k_vs_2k_same_bytes']:+.4f}) | "
            f"**{lc['edu_2k_full']:.4f}** | **{ac['exact_match']*100:.1f}%** | {ao['exact_match']*100:.1f}% | "
            f"{pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f} | {d['tok_per_sec']:.0f} tok/s ({d['prefill_ms']:.1f}ms) |"
        )
    if p_v13.exists():
        r = json.loads(p_v13.read_text())
        lines.append(
            f"| `BReC-v13-18M` (Legacy M29B Ref*) | 503 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{r['kv_8k_kb']:.0f} KB | **{r['code_full']:.4f}** | 0.5654* (64KB) | **{r['edu_full']:.4f}** | "
            f"84.5%* (legacy) | {r['algo_ood']['exact_match']*100:.1f}% | "
            f"{r['passkey']['1K']['ans_bpb']:.2f}/{r['passkey']['8K']['ans_bpb']:.2f} | R3:{r['r3_8k_tps']:.0f} tok/s |"
        )
    for label_prefix, p in [
        ("B0-Standard-18M (1:1 Dense RoPE+SwiGLU)", p_b0),
        ("BReC-DM6L-18M (v0.15.0-18m Flagship)", p_18),
    ]:
        if p.exists():
            r = json.loads(p.read_text())
            lc, ac, ao, pk, d = r["long_context"], r["algo_id_clean_500m"], r["algo_ood"], r["passkey_v2"], r["decode_v2"]["bf16_static"]
            ms = lc["matched_slice"]
            lines.append(
                f"| **{label_prefix}** | 503 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
                f"**{d['kv_fp16_kb']:.0f} KB** | **{lc['code_2k_full']:.4f}** | "
                f"{ms['2K']['code']:.4f}->**{ms['8K']['code']:.4f}** ({lc['code_delta_8k_vs_2k_same_bytes']:+.4f}) | "
                f"**{lc['edu_2k_full']:.4f}** | **{ac['exact_match']*100:.1f}%** | **{ao['exact_match']*100:.1f}%** | "
                f"{pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f} | **{d['tok_per_sec']:.0f} tok/s** ({d['prefill_ms']:.1f}ms) |"
            )
    report = "\n".join(lines) + "\n"
    (out_root / "M47_18M_FLAGSHIP.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir-500", type=str, default="data/mix_500mb")
    p.add_argument("--dir-250", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=503.32)
    args = p.parse_args()

    dir_500 = Path(args.dir_500)
    dir_250 = Path(args.dir_250)
    out_root = Path(args.out_dir)
    clean_algo_path = build_zero_leak_500m_algo_id(dir_500, dir_250)
    run_m47b_b0_18m_job(dir_500, dir_250, out_root / "23_b0_standard_18m_500m", clean_algo_path, train_mb=args.train_mb, resume=True)
    write_m47_full_showdown_report(out_root)


if __name__ == "__main__":
    main()
