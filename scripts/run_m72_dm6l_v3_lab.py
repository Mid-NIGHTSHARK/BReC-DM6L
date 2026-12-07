"""
Milestone 72 — BReC-DM6L-v3 Architecture Lab @ 251.66 MB (Strict 1:1 Single-Variable A/B vs Locked M60-B):
  - M72-A (`v3_canon_engram`): DeepSeek Canonicalized Tokenizer-Compressed Engram (26.7% slot sharing, 0 extra params/KV)
  - M72-B (`v3_asentmax`):     Adaptive-Scalable 1.5-Entmax (ICLR 2026) in global_2 & global_4 (exact 0.0 filler weights)
Identical AMP v2 + NorMuon (2.0e-3 / 1.2e-3) + Shuffled Epoch Packing + Soft-MTP (z_loss=0.0) + eval_v2 + external WT-103.
Saves runs/m72_dm6l_v3_lab/M72_V3_LAB_REPORT.md and per-arm summary.json (auto-skips completed arms).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_m60 import build_m60_model
from brec.brec_dm6l_v3 import StaticBReCDM6LV3Engine, build_canonical_vocab_map, build_m72_v3_model
from brec.eval_v2 import bench_compiled_decode_v2, eval_algo_v2, eval_passkey_v2
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.public_eval import eval_wikitext103_bpb
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m64_brec_bridge_shootout import eval_shard_bpb_exact

DATA_DIR = Path("data/mix_250mb")
OUT_ROOT = Path("runs/m72_dm6l_v3_lab")
M60B_DIR = Path("runs/m25_overnight/42_dm6l_v24_dualeng_14m_250m")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


class EpochWindowLoader:
    """Deterministic zero-repeat shuffled epoch packing matching AMP v2."""

    def __init__(self, tokens: np.ndarray, seq_len: int, lens_np: np.ndarray, seed: int = 42):
        self.tokens = tokens
        self.seq_len = int(seq_len)
        self.lens_np = lens_np
        self.n_win = (len(tokens) - 1) // self.seq_len
        self.rng = np.random.default_rng(seed)
        self.perm = self.rng.permutation(self.n_win)
        self.ptr = 0

    def next_batch(self, batch_size: int) -> Tuple[mx.array, int]:
        out = np.empty((batch_size, self.seq_len), dtype=np.int32)
        for i in range(batch_size):
            if self.ptr >= self.n_win:
                self.perm = self.rng.permutation(self.n_win)
                self.ptr = 0
            w = int(self.perm[self.ptr])
            self.ptr += 1
            off = w * self.seq_len
            out[i] = self.tokens[off : off + self.seq_len]
        n_bytes = int(self.lens_np[out[:, 1:]].sum())
        return mx.array(out, dtype=mx.int32), n_bytes


def eval_m60b_wt103(tok, vb_np: np.ndarray, lens_mx: mx.array, seq_len: int) -> float:
    cache_p = OUT_ROOT / "m60b_wt103_ref.json"
    if cache_p.exists():
        return float(json.loads(cache_p.read_text())["wt103_bpb"])
    m, _ = build_m60_model("dm6l_v24_dualeng", seq_len, vb_np)
    m.load_weights(str(M60B_DIR / "model.safetensors"))
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    wt = float(eval_wikitext103_bpb(m, tok, lens_mx, seq_len=seq_len, batch_size=8)["bpb"])
    cache_p.write_text(json.dumps({"wt103_bpb": round(wt, 4)}, indent=2))
    del m
    gc.collect()
    mx.clear_cache()
    return wt


def run_v3_arm(
    job_key: str,
    label: str,
    tok,
    tr: np.ndarray,
    ve: np.ndarray,
    vc: np.ndarray,
    bpt: float,
    vb_np: np.ndarray,
    lens_np: np.ndarray,
    lut_np: np.ndarray,
    seq_len: int,
    train_mb: float = 251.66,
    smoke_steps: int = 0,
    seed: int = 42,
) -> Dict[str, Any]:
    out_dir = OUT_ROOT / ("smoke_" + job_key if smoke_steps > 0 else job_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary.json"
    if smoke_steps == 0 and sum_path.exists():
        print(f"[{_ts()}] SKIP {job_key} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    mx.clear_cache()
    mx.reset_peak_memory()
    np.random.seed(seed)
    mx.random.seed(seed)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model, cfg = build_m72_v3_model(job_key, seq_len, vb_np, canon_lut_np=lut_np)
    assert_no_zero_dim_params(model)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    micro_b = 8
    grad_accum = 2
    eff_b_step = bpt * (seq_len - 1) * micro_b * grad_accum
    total_steps = smoke_steps if smoke_steps > 0 else max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = 2 if smoke_steps > 0 else max(50, int(0.025 * total_steps))

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=2.0e-3,
        adam_lr=1.2e-3,
        total_steps=total_steps,
        warmup_steps=warmup,
        min_ratio=0.05,
        muon_wd=0.04,
        adam_wd=0.05,
    )
    opt.init(master)
    mx.eval(opt.state)

    inv_accum = 1.0 / float(grad_accum)
    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True)[:2])

    def micro_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def apply_fn(master_p, raw_g):
        grads = tree_map(lambda g: g * inv_accum, raw_g)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        nm = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(nm))
        return nm, gn, opt_nm.learning_rate

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    loader = EpochWindowLoader(tr, seq_len=seq_len, lens_np=lens_np, seed=seed)
    n_params = model.count_parameters()["total"]
    print(
        f"\n[{_ts()}] === START {job_key} ({label}) | params={n_params/1e6:.2f}M | "
        f"steps={total_steps} ({'SMOKE' if smoke_steps else f'{train_mb:.2f} MB'}) ==="
    )

    gate_steps = {1550: "50mb_gate", 3850: "125mb", total_steps - 1: "final"}
    bytes_seen = 0
    t0 = time.perf_counter()
    live_code64 = 0.0
    milestones: Dict[str, Any] = {}

    for step in range(total_steps):
        acc_g = None
        bpb_s = 0.0
        for _ in range(grad_accum):
            xb, bm = loader.next_batch(micro_b)
            lm, bpm, gm = c_grad(xb)
            mx.eval(lm, bpm, gm)
            bv = float(bpm.item())
            if not math.isfinite(bv):
                raise RuntimeError(f"M72 CIRCUIT-BREAKER {job_key} step {step}: non-finite bpb={bv}")
            bytes_seen += bm
            bpb_s += bv
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)

        master, gn, lr = c_apply(master, acc_g)
        mx.eval(master, model.state, opt.state, gn, lr)
        gn_v = float(gn.item())
        if not math.isfinite(gn_v):
            raise RuntimeError(f"M72 CIRCUIT-BREAKER {job_key} step {step}: non-finite gnorm={gn_v}")

        if step == 0 or (step + 1) % 750 == 0 or step in gate_steps:
            dt = max(1e-6, time.perf_counter() - t0)
            bps = bytes_seen / dt
            ca = float(model.effective_char_alpha().item())
            ssm = model.ssmax_mean()
            if step in gate_steps:
                tag = gate_steps[step]
                c64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=64 if smoke_steps == 0 else 8, batch_size=8)
                e64 = eval_shard_bpb_exact(model, ve, lens_mx, seq_len=seq_len, max_seqs=64 if smoke_steps == 0 else 8, batch_size=8)
                live_code64 = c64
                diag = model.diagnostic_metrics()
                milestones[tag] = {"step": step, "mb": round(bytes_seen / 1e6, 1), "code64": round(c64, 4), "edu64": round(e64, 4), "ssmax": round(ssm, 4)}
                print(
                    f"  [{_ts()}] [{tag:9s}] {job_key} step={step+1:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | ca={ca:.3f} SSMax={ssm:.3f} | {diag} | "
                    f"RAM={mx.get_peak_memory()/1e9:.2f} GB | {bps:,.0f} B/s"
                )
            else:
                eta_m = ((total_steps - (step + 1)) * (dt / (step + 1))) / 60.0
                print(
                    f"  [{_ts()}] {job_key} step={step+1:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"lr={float(lr.item()):.5f} | bpb={bpb_s/grad_accum:.4f} | ca={ca:.3f} SSMax={ssm:.3f} | "
                    f"gnorm={gn_v:.3f} | RAM={mx.get_peak_memory()/1e9:.2f} GB | {bps:,.0f} B/s | ETA={eta_m:.1f}m"
                )

    total_sec = time.perf_counter() - t0
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    avg_bps = round(bytes_seen / max(1e-6, total_sec), 1)

    ckpt_path = out_dir / "model.safetensors"
    model.update(master)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    del model, master, opt, opt_nm, c_grad, c_apply
    gc.collect()
    mx.clear_cache()

    reloaded, _ = build_m72_v3_model(job_key, seq_len, vb_np, canon_lut_np=lut_np)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    rel_c64 = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=64 if smoke_steps == 0 else 8, batch_size=8)
    parity_diff = abs(live_code64 - rel_c64)
    print(f"[PARITY CHECK] {job_key} live_Code64={live_code64:.4f} vs reloaded={rel_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 2e-3, f"Reload parity violated: {parity_diff}"

    if smoke_steps > 0:
        eng_s = StaticBReCDM6LV3Engine(reloaded, global_cap=4096)
        pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
        dec = bench_compiled_decode_v2(eng_s, tok, pr_8k, n_tokens=32, n_loops=1)
        print(f"  [SMOKE OK] {job_key} | RAM={peak_gb} GB | {avg_bps:,.0f} B/s | 8K_decode={dec['tok_per_sec']:.1f} tok/s ({dec['kv_fp16_kb']:.1f} KB)")
        del reloaded, eng_s
        gc.collect()
        mx.clear_cache()
        return {"smoke": True, "avg_bps": avg_bps, "peak_gb": peak_gb}

    # Full Calibrated eval_v2 + External WT-103
    c2k_full = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    e2k_full = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=seq_len, max_seqs=0, batch_size=8)
    c2k_m = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len, max_seqs=256, batch_size=8)
    c4k_m = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len * 2, max_seqs=128, batch_size=4)
    c8k_m = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=seq_len * 4, max_seqs=64, batch_size=1)
    e2k_m = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=seq_len, max_seqs=256, batch_size=8)
    e8k_m = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=seq_len * 4, max_seqs=64, batch_size=1)

    wt_bpb = float(eval_wikitext103_bpb(reloaded, tok, lens_mx, seq_len=seq_len, batch_size=8)["bpb"])
    algo_id = eval_algo_v2(reloaded, tok, DATA_DIR / "eval_algo_id_clean.json", max_samples=200)
    algo_ood = eval_algo_v2(reloaded, tok, DATA_DIR / "eval_algo_ood.json", max_samples=200)

    eng = StaticBReCDM6LV3Engine(reloaded, global_cap=4096)
    pk48 = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    dec = bench_compiled_decode_v2(StaticBReCDM6LV3Engine(reloaded, global_cap=4096), tok, pr_8k, n_tokens=256, n_loops=1)

    res = {
        "job": job_key,
        "label": label,
        "params": n_params,
        "train_mb": train_mb,
        "total_min": round(total_sec / 60.0, 1),
        "peak_gb": peak_gb,
        "avg_bps": avg_bps,
        "live_vs_reload_diff": round(parity_diff, 5),
        "char_alpha": round(float(reloaded.effective_char_alpha().item()), 5),
        "ssmax_mean": round(reloaded.ssmax_mean(), 4),
        "diagnostics": reloaded.diagnostic_metrics(),
        "milestones": milestones,
        "long_context": {
            "code_2k_full": round(c2k_full, 4),
            "edu_2k_full": round(e2k_full, 4),
            "code_2k_matched": round(c2k_m, 4),
            "code_4k_matched": round(c4k_m, 4),
            "code_8k_matched": round(c8k_m, 4),
            "edu_2k_matched": round(e2k_m, 4),
            "edu_8k_matched": round(e8k_m, 4),
            "code_delta_8k_vs_2k": round(c8k_m - c2k_m, 4),
            "edu_delta_8k_vs_2k": round(e8k_m - e2k_m, 4),
        },
        "wt103_bpb": round(wt_bpb, 4),
        "algo_id_clean": algo_id,
        "algo_ood": algo_ood,
        "passkey_v2": pk48,
        "decode_v2": {
            "tok_per_sec": round(float(dec["tok_per_sec"]), 1),
            "kv_fp16_kb": round(float(dec["kv_fp16_kb"]), 2),
            "prefill_ms": round(float(dec["prefill_ms"]), 2),
        },
    }
    sum_path.write_text(json.dumps(res, indent=2))
    print(
        f"[{_ts()}] DONE {job_key}: Time={res['total_min']}m | Speed={avg_bps:,.0f} B/s | RAM={peak_gb} GB | "
        f"Code2K={c2k_full:.4f} Code8K={c8k_m:.4f} Edu2K={e2k_full:.4f} WT103={wt_bpb:.4f} | "
        f"AlgoID={100*algo_id['exact_match']:.1f}% OOD={100*algo_ood['exact_match']:.1f}% | "
        f"PK48={pk48['1K']['digit_bpb']:.2f}/{pk48['8K']['digit_bpb']:.2f} | "
        f"Decode={res['decode_v2']['tok_per_sec']} tok/s ({res['decode_v2']['kv_fp16_kb']} KB)"
    )
    del reloaded, eng
    gc.collect()
    mx.clear_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="Run 5-step smoke test + decode check on both arms.")
    args = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, bpt, _, _ = load_mc8k_data(DATA_DIR)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lut_np = build_canonical_vocab_map(tok)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    arms = [
        ("v3_canon_engram", "M72-A: DM6L-v2 + DeepSeek Canonicalized Engram (0 extra params)"),
        ("v3_asentmax", "M72-B: DM6L-v2 + ASEntmax 1.5-Entmax Global-NoPE (ICLR 2026)"),
    ]

    if args.smoke:
        for k, lbl in arms:
            run_v3_arm(k, lbl, tok, tr, ve, vc, bpt, vb_np, lens_np, lut_np, seq_len, smoke_steps=5)
        print("\n=== ALL M72 SMOKE CHECKS PASSED ===")
        return

    m60b_wt = eval_m60b_wt103(tok, vb_np, lens_mx, seq_len)
    m60b = json.loads((M60B_DIR / "summary.json").read_text())

    results = {}
    for k, lbl in arms:
        results[k] = run_v3_arm(k, lbl, tok, tr, ve, vc, bpt, vb_np, lens_np, lut_np, seq_len, train_mb=251.66)

    m60_lc = m60b["long_context"]
    m60_pk = m60b["passkey_v2"]
    m60_dec = m60b["decode_v2"]["bf16_static"]
    rows = [
        "| Model @ `251.66 MB` (`14.13M`) | RAM | Train B/s | SSMax | Code 2K | Code 8K (512K) | Edu 2K | WT-103 | Algo ID | Algo OOD (`vt`) | PK48 1K/8K BPB | 8K Decode (KV) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **M60-B (v2 Locked Baseline)** | `{m60b['peak_gb']:.2f} GB` | `{m60b['avg_bps']:,.0f}` | `{m60b['ssmax_mean']:.3f}` | "
        f"`{m60_lc['code_2k_full']:.4f}` | `{m60_lc['matched_slice']['8K']['code']:.4f}` | `{m60_lc['edu_2k_full']:.4f}` | `{m60b_wt:.4f}` | "
        f"`{100*m60b['algo_id_clean']['exact_match']:.1f}%` | `{100*m60b['algo_ood']['exact_match']:.1f}%` (`{100*m60b['algo_ood']['by_task']['var_trace']:.0f}%`) | "
        f"`{m60_pk['1K']['digit_bpb']:.2f}/{m60_pk['8K']['digit_bpb']:.2f}` | `{m60_dec['tok_per_sec']:.0f} tok/s` (`{m60_dec['kv_fp16_kb']:.0f} KB`) |",
    ]
    for k, _ in arms:
        r = results[k]
        lc, pk, dec = r["long_context"], r["passkey_v2"], r["decode_v2"]
        rows.append(
            f"| **`{k}`** | `{r['peak_gb']:.2f} GB` | `{r['avg_bps']:,.0f}` | `{r['ssmax_mean']:.3f}` | "
            f"`{lc['code_2k_full']:.4f}` | `{lc['code_8k_matched']:.4f}` | `{lc['edu_2k_full']:.4f}` | `{r['wt103_bpb']:.4f}` | "
            f"`{100*r['algo_id_clean']['exact_match']:.1f}%` | `{100*r['algo_ood']['exact_match']:.1f}%` (`{100*r['algo_ood']['by_task']['var_trace']:.0f}%`) | "
            f"`{pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f}` | `{dec['tok_per_sec']:.0f} tok/s` (`{dec['kv_fp16_kb']:.0f} KB`) |"
        )

    report = (
        "# Milestone 72 — `BReC-DM6L-v3` Architecture Lab @ `251.66 MB` (`1:1` vs. Locked `M60-B`)\n\n"
        + "\n".join(rows)
        + "\n"
    )
    (OUT_ROOT / "M72_V3_LAB_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
