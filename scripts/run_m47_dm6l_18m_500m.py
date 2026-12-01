"""
Milestone 47A — Flagship 18M Scale-Up: BReC-DM6L-18M (18.67M) @ 503.32 MB (~110-125 min on M4 Max).
  - Architecture: 6-Layer Untied Dual-Memory (d=512, 8h/4kv, d_head=64, d_ffn=1792, 16B CharHead-8k,
                  Prelude FG2-GDN+ 6x32=192 [24 KB], Depth-2 Global-NoPE SSMax-Sink, 4x SWA-128, Canon-k4, V0).
  - Training:     True FP32-Master + BF16-Compute AMP v2 (3-way wd=0.0 + 100% Shuffled Epoch Packing on
                  data/mix_500mb, auto-resumable every 2,500 steps, peak_lr=1.8e-3, adam_lr=1.1e-3).
  - Eval:         Calibrated eval_v2 + strictly zero-leak eval_algo_id_clean_500m.json verified against
                  BOTH data/mix_250mb/train.bin and data/mix_500mb/train.bin.
Writes runs/m25_overnight/M47_18M_FLAGSHIP.md.
"""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Set

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    load_v2_checkpoint,
    save_v2_checkpoint,
    summarize_optimizer_partition,
)
from brec.brec_dm6l_18m import build_dm6l_18m_engine, build_dm6l_18m_model
from brec.eval_v2 import (
    bench_compiled_decode_v2,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
    extract_train_algo_lines,
)
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace
from scripts.run_m12_pareto import load_token_shard
from scripts.run_m26b_v12_1 import eval_v12_1_shard


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def load_500mb_mc8k_data(dir_500: Path, dir_250: Path):
    c500 = dir_500 / "mc8k_v3"
    c250 = dir_250 / "mc8k_v3"
    m500 = json.loads((c500 / "meta.json").read_text())
    tok_p = c500 / "morphchar_8192.json"
    if not tok_p.exists():
        tok_p = c250 / "morphchar_8192.json"
    tok = Tokenizer.from_file(str(tok_p))
    tr = load_token_shard(str(c500 / "train.u16.bin"))
    ve = load_token_shard(str(c250 / "val_edu.u16.bin"))
    vc = load_token_shard(str(c250 / "val_code.u16.bin"))
    bpt = float(m500["train"]["bpt"]) if "train" in m500 and "bpt" in m500["train"] else float(m500.get("bpt", 2.785))
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    return tok, tr, ve, vc, bpt, vb_np, lens_np


def build_zero_leak_500m_algo_id(dir_500: Path, dir_250: Path, seed: int = 50091) -> Path:
    """Builds 200 balanced ID algo pairs verified 0% overlap against BOTH 250MB and 500MB train.bin."""
    clean_path = dir_250 / "eval_algo_id_clean_500m.json"
    t_lines: Set[str] = extract_train_algo_lines(dir_250 / "train.bin")
    t_lines |= extract_train_algo_lines(dir_500 / "train.bin")

    if not clean_path.exists():
        rng = random.Random(seed)
        pairs: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for task, count in [(0, 67), (1, 67), (2, 66)]:
            got, attempts = 0, 0
            while got < count:
                attempts += 1
                if task == 0:
                    steps = 3 if (attempts < 4000 and rng.random() < 0.5) else 4
                    p, a = gen_mod_chain(rng, steps)
                elif task == 1:
                    p, a = gen_multi_digit_add(rng, rng.randint(3, 4))
                else:
                    p, a = gen_var_trace(rng, rng.randint(3, 4))
                line = f"{p}{a}".strip()
                if line in t_lines or line in seen:
                    continue
                seen.add(line)
                pairs.append({"prompt": p, "answer": a, "task": task})
                got += 1
        rng.shuffle(pairs)
        clean_path.write_text(json.dumps(pairs, indent=2))

    chk = json.loads(clean_path.read_text())
    leaks = sum(1 for it in chk if f"{it['prompt']}{it['answer']}".strip() in t_lines)
    assert leaks == 0, f"BUG: {clean_path} has {leaks} leaks against 250MB+500MB train.bin!"
    print(f"[{_ts()}] Verified {clean_path.name}: 0/{len(chk)} leaks against {len(t_lines):,} unique train algo lines.")
    return clean_path


def run_m47_18m_job(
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
        print(f"[{_ts()}] SKIP brec_dm6l_18m_500m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume_ckpt"
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, vb_np, lens_np = load_500mb_mc8k_data(dir_500, dir_250)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model, cfg = build_dm6l_18m_model(vb_np, seq_len=seq_len)
    assert_no_zero_dim_params(model)
    mx.eval(model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(100, int(0.025 * total_steps))

    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=1.8e-3, adam_lr=1.1e-3,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.08, adam_wd=0.10,
    )
    opt.init(master_params)
    mx.eval(opt.state)

    loader = ShuffledEpochTokenLoader(tr, lens_np, seq_len, seed=seed)
    start_step, bytes_seen = 0, 0
    if resume and (resume_dir / "trainer_meta.json").exists():
        start_step, bytes_seen, master_params, _ = load_v2_checkpoint(
            resume_dir, model, master_params, opt, loader
        )
        print(f"[{_ts()}] RESUMED brec_dm6l_18m_500m from step {start_step}/{total_steps} ({bytes_seen/1e6:.2f} MB)")

    part = summarize_optimizer_partition(master_params, cfg.vocab_size)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(
        model,
        lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2],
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
        f"\n[{_ts()}] === START brec_dm6l_18m_500m (FLAGSHIP 6L DUAL-MEMORY 18M) | Total={part['total']/1e6:.2f}M "
        f"(NorMuon={part['normuon']/1e6:.2f}M | AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}) ==="
    )
    print(f"  d=512 8h/4kv d_ffn=1792 FG2=6x32 | AMP v2 (3-Way wd=0.0 + 100% Epoch Packing on mix_500mb) | seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB)")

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
            ca_v = float(model.char_alpha.astype(mx.float32)[0].item())
            ssm_v = model.ssmax_mean()
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ca": round(ca_v, 3), "ssmax_mean": round(ssm_v, 3),
                "grad_norm": round(float(gn.item()), 4), "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:6s}] dm6l_18m step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            else:
                print(
                    f"  [{_ts()}] dm6l_18m step={step:5d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | ca={ca_v:.3f} SSMax={ssm_v:.3f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = session_bytes / max(1e-6, total_sec)

    live_c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    saver, _ = build_dm6l_18m_model(vb_np, seq_len=seq_len)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_dm6l_18m_model(vb_np, seq_len=seq_len)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = eval_v12_1_shard(reloaded, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=1)["bpb_64_seqs"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [PARITY CHECK] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002, f"Reload parity mismatch: live={live_c64} vs reload={reload_c64}"

    eng = build_dm6l_18m_engine(reloaded, global_cap=4096)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    decode_v2 = {"bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)}

    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    algo_clean_500 = eval_algo_v2(reloaded, tok, clean_algo_path, max_samples=200)
    algo_clean_250 = eval_algo_v2(reloaded, tok, dir_250 / "eval_algo_id_clean.json", max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, dir_250 / "eval_algo_ood.json", max_samples=200)

    summary = {
        "job": "brec_dm6l_18m_500m", "label": "BReC-DM6L-18M (6L Untied DualMem Flagship)",
        "params": part["total"], "partition": {k: v for k, v in part.items() if k != "nowd_keys"},
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "live_vs_reload_diff": round(parity_diff, 6),
        "char_alpha": round(float(reloaded.char_alpha.astype(mx.float32)[0].item()), 5),
        "ssmax_mean": round(reloaded.ssmax_mean(), 4),
        "long_context": lc, "passkey_v2": pk,
        "algo_id_clean_500m": algo_clean_500, "algo_id_clean_250m": algo_clean_250, "algo_ood": algo_ood,
        "decode_v2": decode_v2,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    ms = lc["matched_slice"]
    d = decode_v2["bf16_static"]
    print(
        f"[{_ts()}] DONE brec_dm6l_18m_500m: Time={total_sec/60:.1f}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb:.2f} GB | "
        f"CodeFull={lc['code_2k_full']:.4f} | 512KB Code 2K->8K={ms['2K']['code']:.4f}->{ms['8K']['code']:.4f} | "
        f"EduFull={lc['edu_2k_full']:.4f} | CleanAlgo500M={algo_clean_500['exact_match']*100:.1f}% {algo_clean_500['by_task']} | "
        f"OOD={algo_ood['exact_match']*100:.1f}% {algo_ood['by_task']} | "
        f"PK48 1K/8K EM={pk['1K']['greedy_em_pct']:.1f}%/{pk['8K']['greedy_em_pct']:.1f}% (BPB={pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f}) | "
        f"Decode={d['tok_per_sec']:.0f} tok/s ({d['kv_fp16_kb']:.0f} KB, {d['prefill_ms']:.1f}ms)"
    )
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_m47_report(out_root: Path):
    p_18 = out_root / "22_brec_dm6l_18m_500m" / "summary.json"
    p_9 = out_root / "18_brec_dm6l_9m_250m" / "summary.json"
    p_v13 = out_root / "9_v13_18m_500m" / "summary.json"

    lines = [
        "# Milestone 47A — Flagship `BReC-DM6L-18M` (`503.32 MB`) Scale-Up Report (Calibrated `eval_v2`)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — AMP v2 + Zero-Leak 500M Algo + Matched 512 KB Long Context)*",
        "",
        "| Flagship Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K Full | Code 8K (512KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | PK48 1K/8K EM (BPB) | Decode @ 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if p_9.exists():
        r = json.loads(p_9.read_text())
        lc, ac, ao, pk, d = r["long_context"], r["algo_id_clean"], r["algo_ood"], r["passkey_v2"], r["decode_v2"]["bf16_static"]
        lines.append(
            f"| **BReC-DM6L-9M (`v0.15.0`)** | 252 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{d['kv_fp16_kb']:.0f} KB | **{lc['code_2k_full']:.4f}** | {lc['matched_slice']['8K']['code']:.4f} | **{lc['edu_2k_full']:.4f}** | "
            f"**{ac['exact_match']*100:.1f}%** | {ao['exact_match']*100:.1f}% | "
            f"{pk['1K']['greedy_em_pct']:.0f}%/{pk['8K']['greedy_em_pct']:.0f}% ({pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f}) | "
            f"{d['tok_per_sec']:.0f} tok/s ({d['prefill_ms']:.1f}ms) |"
        )
    if p_v13.exists():
        r = json.loads(p_v13.read_text())
        lines.append(
            f"| `BReC-v13-18M` (Legacy M29B Ref*) | 503 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{r['kv_8k_kb']:.0f} KB | **{r['code_full']:.4f}** | 0.5654* (64KB) | **{r['edu_full']:.4f}** | "
            f"84.5%* (legacy) | {r['algo_ood']['exact_match']*100:.1f}% | "
            f"0%/0% ({r['passkey']['1K']['ans_bpb']:.2f}/{r['passkey']['8K']['ans_bpb']:.2f}) | "
            f"R3:{r['r3_8k_tps']:.0f} tok/s |"
        )
    if p_18.exists():
        r = json.loads(p_18.read_text())
        lc, ac, ao, pk, d = r["long_context"], r["algo_id_clean_500m"], r["algo_ood"], r["passkey_v2"], r["decode_v2"]["bf16_static"]
        lines.append(
            f"| **BReC-DM6L-18M (M47A Flagship)** | 503 MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | {r['avg_bps']:,.0f} | "
            f"{d['kv_fp16_kb']:.0f} KB | **{lc['code_2k_full']:.4f}** | **{lc['matched_slice']['8K']['code']:.4f}** | **{lc['edu_2k_full']:.4f}** | "
            f"**{ac['exact_match']*100:.1f}%** | **{ao['exact_match']*100:.1f}%** | "
            f"{pk['1K']['greedy_em_pct']:.1f}%/{pk['8K']['greedy_em_pct']:.1f}% ({pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f}) | "
            f"**{d['tok_per_sec']:.0f} tok/s** ({d['prefill_ms']:.1f}ms) |"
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
    run_m47_18m_job(dir_500, dir_250, out_root / "22_brec_dm6l_18m_500m", clean_algo_path, train_mb=args.train_mb, resume=True)
    write_m47_report(out_root)


if __name__ == "__main__":
    main()
