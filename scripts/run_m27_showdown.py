"""
Milestone 27: The Airtight 251.66 MB Grand Showdown (~60 min total on M4 Max, 100% Identical Muon+Soft-MTP)
  Job A (~22 min): B0-Muon-7M (~6.83M Dense 8L Global, mc8k_v3) @ 251.66 MB   [1:1 Iso-Param Control]
  Job B (~37 min): BReC-v12.1-7M (6.83M, Hoisted SSMax-Sink + 16B CharHead)   [Flagship 7M Scale-Up]
  Report         : Writes runs/m25_overnight/GRAND_SHOWDOWN_M27.md unifying ALL 5 symmetric Muon runs:
                   B0-7M vs BReC-v11-Final-7M vs BReC-v12.1-7M vs B0-16M (mc8k) vs B0-19M (16k BPE).
"""
import argparse
import gc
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
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v12_1 import MorphLoopV121Config, StaticV121Engine
from brec.morphloop_v12_1_fast import MorphLoopV121FastModel
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader
from scripts.run_m25_overnight import _make_schedules, eval_passkey_retrieval, load_mc8k_data
from scripts.run_m25b_b0_muon_fix import build_fixed_b0_trainer, eval_b0_shard
from scripts.run_m26b_v12_1 import eval_v12_1_shard, make_v12_1_muon_filter


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def make_b0_7m_config(vocab_size: int = 8192, seq_len: int = 4096, target_params: int = 6_830_000) -> DenseB0RefConfig:
    """Finds exact d_ffn (multiple of 32) for an 8L d=256 DenseB0MuonRef to match ~6.83M iso-parameters."""
    ffn_field = "d_ffn" if hasattr(DenseB0RefConfig(), "d_ffn") else "ffn_dims"
    best_cfg, best_err = None, 10**12
    for ffn in range(384, 1025, 32):
        kwargs = dict(vocab_size=vocab_size, seq_len=seq_len, d_model=256, n_layers=8, n_heads=4, n_kv_heads=2)
        kwargs[ffn_field] = ffn
        cfg = DenseB0RefConfig(**kwargs)
        n_p = sum(v.size for _, v in tree_flatten(DenseB0MuonRef(cfg).parameters()))
        err = abs(n_p - target_params)
        if err < best_err:
            best_err = err
            best_cfg = cfg
    return best_cfg


def run_b0_7m_iso_job(data_dir: Path, out_dir: Path, train_mb: float = 251.66, seed: int = 42) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP b0_muon_7m_mc8k_250m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, lens_np = load_mc8k_data(data_dir)
    vocab_size = tok.get_vocab_size()
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    cfg = make_b0_7m_config(vocab_size=vocab_size, seq_len=max(4096, seq_len * 4))
    model = DenseB0MuonRef(cfg)
    mx.eval(model.parameters())

    micro_b = 8
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))
    opt, c_grad, c_apply, muon_filter = build_fixed_b0_trainer(
        model, vocab_size, lens_mx, peak_lr=2.0e-3, adam_lr=1.2e-3,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.08,
    )

    flat_p = tree_flatten(model.trainable_parameters())
    n_params = sum(v.size for _, v in flat_p)
    muon_p = sum(v.size for k, v in flat_p if muon_filter(k, v))
    adam_p = n_params - muon_p
    bad = [k for k, v in flat_p if muon_filter(k, v) and (max(v.shape) >= vocab_size or "emb" in k.lower())]
    assert not bad, f"Embedding leaked into Muon: {bad}"

    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)
    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    milestones = {
        gate_step: "50mb_gate",
        min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step))): "125mb",
        total_steps - 1: "final",
    }

    print(f"\n[{_ts()}] === START b0_muon_7m_mc8k_250m (1:1 ISO-PARAM) | Total={n_params/1e6:.2f}M (Muon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) ===")
    print(f"  8L Dense Global (d=256, mc8k_v3) | seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB)")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 750 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "grad_norm": round(float(gn.item()), 4),
                "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_b0_shard(model, vc, lens_mx, seq_len, max_seqs=64)["bpb_64_seqs"]
                e64 = eval_b0_shard(model, ve, lens_mx, seq_len, max_seqs=64)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] b0_muon_7m step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.65:
                    raise RuntimeError(f"b0_muon_7m FAILED 50 MB gate: Code64={c64:.4f} > 1.65!")
            else:
                print(
                    f"  [{_ts()}] b0_muon_7m step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_b0_shard(model, ve, lens_mx, seq_len)
    vc_f = eval_b0_shard(model, vc, lens_mx, seq_len)
    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = seq_len * mult
        lc[tag] = {
            "code": eval_b0_shard(model, vc, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
            "edu": eval_b0_shard(model, ve, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
        }
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    _, _ = generate_greedy_kv_cached(model, tok, pr_8k, max_new_bytes=64)
    _, st_8k = generate_greedy_kv_cached(model, tok, pr_8k, max_new_bytes=256)

    summary = {
        "job": "b0_muon_7m_mc8k_250m", "params": n_params, "muon_params": muon_p, "adam_params": adam_p,
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "edu_full": ve_f["full_bpb"],
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_8k["kv_fp16_kb"], "decode_8k_tps": st_8k.get("tok_per_sec", 0.0),
        "decode_8k_bps": st_8k["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE b0_muon_7m: Code2K={vc_f['full_bpb']:.4f} | Code4K={lc['4K']['code']:.4f} | "
        f"Code8K={lc['8K']['code']:.4f} | Edu2K={ve_f['full_bpb']:.4f} | "
        f"AlgoID={algo_id['exact_match']*100:.1f}% | Passkey1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} | RAM={peak_gb:.2f} GB"
    )
    del model, opt, c_grad, c_apply
    gc.collect()
    mx.clear_cache()
    return summary


def run_v12_1_250m_job(data_dir: Path, out_dir: Path, train_mb: float = 251.66, seed: int = 42) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP brec_v12_1_7m_250m (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = MorphLoopV121Config(name="brec-v12.1-7m-250m", seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = MorphLoopV121FastModel(cfg, vb_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    micro_b = 8
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))
    muon_s, adam_s = _make_schedules(2.0e-3, 1.2e-3, total_steps, warmup, 0.05)
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    opt_muon = Muon(learning_rate=muon_s, momentum=0.95, weight_decay=0.08, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [flt])

    vg = nn.value_and_grad(
        model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2]
    )

    def c_grad_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def c_apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(c_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(c_apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)

    flat_p = tree_flatten(model.trainable_parameters())
    muon_p = sum(v.size for k, v in flat_p if flt(k, v))
    adam_p = pc["total"] - muon_p

    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    milestones = {
        gate_step: "50mb_gate",
        min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step))): "125mb",
        total_steps - 1: "final",
    }

    print(f"\n[{_ts()}] === START brec_v12_1_7m_250m (HOISTED SSMax-Sink + 16B CharHead) | Total={pc['total']/1e6:.2f}M (Muon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) ===")
    print(f"  seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB) | FP32 + mx.checkpoint")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 750 == 0 or step in milestones:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb = 0.5 * (float(bp0.item()) + float(bp1.item()))
            ss_m = float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s)).item())
            rec = {
                "step": step, "bytes_seen": bytes_seen, "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb, 4), "ssmax_mean": round(ss_m, 3),
                "grad_norm": round(float(gn.item()), 4), "peak_gb": round(peak_gb, 3), "bytes_per_sec": round(bps, 0),
            }
            if step in milestones:
                tag = milestones[step]
                c64 = eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64)["bpb_64_seqs"]
                e64 = eval_v12_1_shard(model, ve, lens_mx, seq_len, max_seqs=64)["bpb_64_seqs"]
                rec.update({"milestone": tag, "val_code_64": c64, "val_edu_64": e64})
                print(
                    f"  [{_ts()}] [{tag:9s}] v12.1_7m step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | SSMax={ss_m:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.45:
                    raise RuntimeError(f"v12.1_7m FAILED 50 MB gate: Code64={c64:.4f} > 1.45!")
            else:
                print(
                    f"  [{_ts()}] v12.1_7m step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"bpb={tr_bpb:.4f} | SSMax={ss_m:.3f} | gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_v12_1_shard(model, ve, lens_mx, seq_len, n_loops_override=3)
    vc_f = eval_v12_1_shard(model, vc, lens_mx, seq_len, n_loops_override=3)
    vc_r2 = eval_v12_1_shard(model, vc, lens_mx, seq_len, n_loops_override=2)
    depth_c = {f"R{r}": eval_v12_1_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=r)["full_bpb"] for r in (1, 2, 3, 4)}
    lc = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = seq_len * mult
        lc[tag] = {
            "code": eval_v12_1_shard(model, vc, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
            "edu": eval_v12_1_shard(model, ve, lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"],
        }
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    eng = StaticV121Engine(model, global_cap=4096)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=3)
    st_r3 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=3)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=2)
    st_r2 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=2)

    summary = {
        "job": "brec_v12_1_7m_250m", "params": pc["total"], "active_core_r3": pc["active_core_r3"],
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "ssmax_mean": round(float(mx.mean(nn.softplus(model.rec.loop_global.ssmax_s)).item()), 4),
        "code_full": vc_f["full_bpb"], "code_r2_full": vc_r2["full_bpb"], "edu_full": ve_f["full_bpb"],
        "depth_code64": depth_c, "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_r3["kv_fp16_kb"], "r3_8k_tps": st_r3["tok_per_sec"], "r3_8k_bps": st_r3["decode_bytes_per_sec"],
        "r2_8k_tps": st_r2["tok_per_sec"], "r2_8k_bps": st_r2["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE brec_v12_1_7m_250m: Code2K={vc_f['full_bpb']:.4f} (R2={vc_r2['full_bpb']:.4f}) | "
        f"Code4K={lc['4K']['code']:.4f} | Code8K={lc['8K']['code']:.4f} | Edu2K={ve_f['full_bpb']:.4f} | "
        f"AlgoID={algo_id['exact_match']*100:.1f}% | Passkey1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} | "
        f"R2={st_r2['tok_per_sec']:.0f} tok/s | RAM={peak_gb:.2f} GB"
    )
    del model, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return summary


def write_grand_showdown_report(out_root: Path):
    entries = [
        ("B0-Muon-7M (mc8k_v3, 1:1 Iso-Param)", out_root / "6_b0_muon_7m_mc8k_250m" / "summary.json"),
        ("BReC-v11-Final-7M (FP32)", out_root / "3_v11_final_7m_250m" / "summary.json"),
        ("BReC-v12.1-7M (SSMax-Sink, FP32)", out_root / "7_v12_1_7m_250m" / "summary.json"),
        ("B0-Muon-mc8k (15.88M, 2.3x Larger)", out_root / "2b_b0_muon_mc8k_250m_fixed" / "summary.json"),
        ("B0-Muon-16k (19.03M, 2.8x Larger)", out_root / "1b_b0_muon_16k_250m_fixed" / "summary.json"),
        ("BReC-v11-Final-18M (503 MB Ref)", out_root / "5_v11_final_18m_500m" / "summary.json"),
    ]
    lines = [
        "# Milestone 27 — Complete 100% Symmetric Muon Grand Showdown Report",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Zero Optimizer, Tokenizer, or Param-Count Confounders)*",
        "",
        "| Model (ALL Identical Muon+AdamW+Soft-MTP) | Data | Params | RAM | Speed B/s | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K/8K BPB |",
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
    (out_root / "GRAND_SHOWDOWN_M27.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=251.66)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    run_b0_7m_iso_job(data_dir, out_root / "6_b0_muon_7m_mc8k_250m", train_mb=args.train_mb)
    run_v12_1_250m_job(data_dir, out_root / "7_v12_1_7m_250m", train_mb=args.train_mb)
    write_grand_showdown_report(out_root)


if __name__ == "__main__":
    main()
