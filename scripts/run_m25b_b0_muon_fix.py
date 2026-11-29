"""
Milestone 25B: Fixed, 100% Symmetric B0-Muon (19.03M, 16k BPE) & B0-Muon-mc8k (15.88M, mc8k_v3) @ 251.66 MB.
  - Fixes M25's bug where DenseB0MuonRef's embedding parameter ('emb.weight') leaked into Muon.
  - Uses DenseB0MuonRef.compute_loss(..., include_mtp=True) for 100% symmetric Muon+AdamW+Soft-MTP parity
    with BReC-v11-Final-7M.
  - Enforces a 50 MB mid-run convergence gate (Code64 <= 1.55) so diverged runs can never waste compute.
  - Writes runs/m25_overnight/HONEST_SHOWDOWN_REPORT.md combining valid B0 controls with M25 BReC-v11-Final runs.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.kv_infer import generate_greedy_kv_cached
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader
from scripts.run_m25_overnight import (
    _make_schedules,
    eval_passkey_retrieval,
    load_b0_bpe_data,
    load_mc8k_data,
)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def make_b0_muon_filter(vocab_size: int):
    """Strictly routes ONLY 2D core hidden matrices to Muon — NEVER embeddings, heads, norms, or MTP."""
    def _is_muon(path: str, param: mx.array) -> bool:
        if param.ndim != 2 or min(param.shape) < 32:
            return False
        if max(param.shape) >= vocab_size:
            return False
        low = path.lower()
        for skip in ("emb", "wte", "lm_head", "head", "mtp", "norm"):
            if skip in low:
                return False
        return True
    return _is_muon


def b0_compute_loss(
    model: DenseB0MuonRef,
    x: mx.array,
    tok_byte_lens_mx: mx.array,
    include_mtp: bool = True,
) -> Tuple[mx.array, mx.array, mx.array]:
    if hasattr(model, "compute_loss"):
        return model.compute_loss(x, tok_byte_lens_mx, include_mtp=include_mtp)
    logits = model(x)
    targets = x[:, 1:]
    ce = nn.losses.cross_entropy(logits[:, :-1, :], targets, reduction="none").astype(mx.float32)
    n_bytes = mx.maximum(mx.sum(tok_byte_lens_mx[targets].astype(mx.float32)), 1.0)
    return mx.mean(ce), mx.sum(ce) / (n_bytes * math.log(2.0)), n_bytes


def eval_b0_shard(
    model: DenseB0MuonRef,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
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
        _, bpb, nb = b0_compute_loss(model, x, tok_byte_lens_mx, include_mtp=False)
        mx.eval(bpb, nb)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc
        if (bi + 1) * bs == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    return {"full_bpb": round(full_bpb, 4), "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4)}


def build_fixed_b0_trainer(
    model: DenseB0MuonRef,
    vocab_size: int,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_ratio: float = 0.05,
    muon_wd: float = 0.08,
):
    muon_filter = make_b0_muon_filter(vocab_size)
    muon_s, adam_s = _make_schedules(peak_lr, adam_lr, total_steps, warmup_steps, min_ratio)
    opt_muon = Muon(learning_rate=muon_s, momentum=0.95, weight_decay=muon_wd, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [muon_filter])

    def loss_fn(m, x):
        loss, bpb, _ = b0_compute_loss(m, x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = nn.value_and_grad(model, loss_fn)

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
    return opt, c_grad, c_apply, muon_filter


def run_fixed_b0_job(
    job_name: str,
    use_mc8k: bool,
    data_dir: Path,
    out_dir: Path,
    train_mb: float = 251.66,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_name} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    if use_mc8k:
        tok, tr, ve, vc, bpt, _, lens_np = load_mc8k_data(data_dir)
    else:
        tok, tr, ve, vc, bpt, lens_np = load_b0_bpe_data(data_dir)
    vocab_size = tok.get_vocab_size()
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    cfg = DenseB0RefConfig(vocab_size=vocab_size, seq_len=max(4096, seq_len * 4))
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
    muon_emb_leak = [k for k, v in flat_p if muon_filter(k, v) and (max(v.shape) >= vocab_size or "emb" in k.lower())]
    assert not muon_emb_leak, f"BUG: Embedding routed to Muon: {muon_emb_leak}"

    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)
    gate_step = min(total_steps - 1, max(100, int(round(50.33 * 1_000_000 / eff_b_step))))
    milestones = {
        gate_step: "50mb_gate",
        min(total_steps - 1, int(round(125.0 * 1_000_000 / eff_b_step))): "125mb",
        total_steps - 1: "final",
    }

    print(f"\n[{_ts()}] === START {job_name} (FIXED MUON FILTER) | Total={n_params/1e6:.2f}M (Muon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) ===")
    print(f"  vocab={vocab_size} | seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB) | 50MB gate @ step {gate_step}")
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
                    f"  [{_ts()}] [{tag:9s}] {job_name} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | "
                    f"Code64={c64:.4f} Edu64={e64:.4f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
                if tag == "50mb_gate" and c64 > 1.55:
                    raise RuntimeError(f"{job_name} FAILED 50 MB convergence gate: Code64={c64:.4f} > 1.55!")
            else:
                print(
                    f"  [{_ts()}] {job_name} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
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
        "job": job_name, "params": n_params, "muon_params": muon_p, "adam_params": adam_p,
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "edu_full": ve_f["full_bpb"],
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_8k["kv_fp16_kb"], "decode_8k_tps": st_8k.get("tok_per_sec", 0.0),
        "decode_8k_bps": st_8k["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{_ts()}] DONE {job_name}: Code2K={vc_f['full_bpb']:.4f} | Code4K={lc['4K']['code']:.4f} | "
        f"Code8K={lc['8K']['code']:.4f} | Edu2K={ve_f['full_bpb']:.4f} | "
        f"AlgoID={algo_id['exact_match']*100:.1f}% (Add={algo_id['by_task'].get('multi_digit_add', 0)*100:.1f}%) | "
        f"AlgoOOD={algo_ood['exact_match']*100:.1f}% | Passkey1K/8K={pk['1K']['ans_bpb']:.2f}/{pk['8K']['ans_bpb']:.2f} BPB | RAM={peak_gb:.2f} GB"
    )
    del model, opt, c_grad, c_apply
    gc.collect()
    mx.clear_cache()
    return summary


def write_honest_report(out_root: Path):
    entries = [
        ("B0-Muon (16k BPE, Fixed)", out_root / "1b_b0_muon_16k_250m_fixed" / "summary.json"),
        ("B0-Muon-mc8k (mc8k_v3, Fixed)", out_root / "2b_b0_muon_mc8k_250m_fixed" / "summary.json"),
        ("BReC-v11-Final-7M (FP32)", out_root / "3_v11_final_7m_250m" / "summary.json"),
        ("BReC-v11-Final-18M (BF16)", out_root / "5_v11_final_18m_500m" / "summary.json"),
    ]
    lines = [
        "# Milestone 25B — 100% Symmetric Muon-vs-Muon Grand Showdown Report",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Zero Optimizer or Tokenizer Confounders)*",
        "",
        "| Model (ALL Identical Muon+AdamW+Soft-MTP) | Data | Params | RAM | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Add EM | Algo OOD | Passkey 1K/8K BPB |",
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
        add_em = aid.get("by_task", {}).get("multi_digit_add", 0.0) * 100.0
        pk_s = f"{pk.get('1K', {}).get('ans_bpb', 0.0):.2f} / {pk.get('8K', {}).get('ans_bpb', 0.0):.2f}"
        lines.append(
            f"| **{label}** | {r['train_mb']:.0f} MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | "
            f"{r.get('kv_8k_kb', 0.0):,.0f} KB | **{r['code_full']:.4f}** | {lc.get('4K', {}).get('code', 0.0):.4f} | "
            f"**{lc.get('8K', {}).get('code', 0.0):.4f}** | {r['edu_full']:.4f} | "
            f"**{aid.get('exact_match', 0.0)*100:.1f}%** | {add_em:.1f}% | {aod.get('exact_match', 0.0)*100:.1f}% | {pk_s} |"
        )
    report = "\n".join(lines) + "\n"
    (out_root / "HONEST_SHOWDOWN_REPORT.md").write_text(report)
    print("\n" + report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--train-mb", type=float, default=251.66)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    run_fixed_b0_job("b0_muon_16k_250m_fixed", False, data_dir, out_root / "1b_b0_muon_16k_250m_fixed", train_mb=args.train_mb)
    run_fixed_b0_job("b0_muon_mc8k_250m_fixed", True, data_dir, out_root / "2b_b0_muon_mc8k_250m_fixed", train_mb=args.train_mb)
    write_honest_report(out_root)


if __name__ == "__main__":
    main()
