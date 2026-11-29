"""
Stage 0 Forensic Autopsy on Saved Milestone 6B Checkpoints (Zero Retraining):
  1. 100% Full-Shard Exact-Byte BPB Audit across all 4.19 MB of val_edu and val_code
     (comparing 8-batch, 16-batch, 32-batch slices vs 100% shard + local vs global BPT for Dense).
  2. Zero-Retraining Overflow Probe: evaluates saved R4c with max_chunks=512 vs 640.
  3. Fair BPE Trailing-Space Audit: fixes BPE trailing-space tokenization on B0/B1 for
     all 4 demo prompts + all 200 ID & 200 OOD algo exact-match + prefix-aligned Answer-Only BPB.
  4. Exact KV-Cache Footprint Table (KB at 2KB / 8KB / 32KB contexts) & Live Generation Speed.
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from brec import BReCModel, get_config
from brec.baselines import DenseBPEModel, get_dense_config
from brec.eval import (
    TASK_NAMES,
    generate_brec_speculative,
    generate_dense_greedy,
    generate_dense_sampled,
)


def _load_token_array(tok_path: str, expected_tokens: int) -> np.ndarray:
    p = Path(tok_path)
    elem_bytes = round(p.stat().st_size / max(1, expected_tokens))
    dtype = np.uint16 if elem_bytes == 2 else np.int32
    arr = np.fromfile(str(p), dtype=dtype)
    return arr


def _load_checkpoint(run_dir: Path):
    meta = json.loads((run_dir / "run_meta.json").read_text())
    arch = meta["arch"]
    preset = meta["preset"]
    if arch == "brec":
        cfg = get_config(preset)
        if "seq_len" in meta:
            cfg.seq_len = int(meta["seq_len"])
        if "mtp_heads" in meta:
            cfg.mtp_heads = int(meta["mtp_heads"])
        model = BReCModel(cfg)
    else:
        cfg = get_dense_config(preset)
        if "seq_len" in meta:
            cfg.seq_len = int(meta["seq_len"])
        if "vocab_size" in meta:
            cfg.vocab_size = int(meta["vocab_size"])
        if "mtp_heads" in meta:
            cfg.mtp_heads = int(meta["mtp_heads"])
        model = DenseBPEModel(cfg)

    if meta.get("use_bf16", False):
        model.set_dtype(mx.bfloat16)
    model.load_weights(str(run_dir / "model.safetensors"))
    mx.eval(model.parameters())
    return model, cfg, meta


def audit_brec_full_shard(
    model: BReCModel,
    byte_path: str,
    max_chunks: int,
    batch_size: int = 8,
) -> Dict[str, Any]:
    orig_mc = model.chunker.max_chunks
    model.chunker.max_chunks = max_chunks
    raw = np.fromfile(byte_path, dtype=np.uint8)
    L = model.cfg.seq_len
    n_seq = len(raw) // L
    seqs = raw[: n_seq * L].reshape(n_seq, L)

    cum_nll = 0.0
    cum_bytes = 0
    cum_ovf = 0.0
    cum_csz = 0.0
    slices: Dict[str, float] = {}
    t0 = time.perf_counter()

    n_batches = n_seq // batch_size
    for b_idx in range(n_batches):
        batch_np = seqs[b_idx * batch_size : (b_idx + 1) * batch_size]
        x = mx.array(batch_np, dtype=mx.int32)
        logits, info = model(x, num_loops=1, training=False)
        loss_sum = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="sum")
        ovf = info["chunk_aux"]["overflow_frac"]
        csz = info["chunk_aux"]["mean_chunk_size"]
        mx.eval(loss_sum, ovf, csz)

        cum_nll += float(loss_sum.item())
        cum_bytes += batch_size * (L - 1)
        cum_ovf += float(ovf.item())
        cum_csz += float(csz.item())

        # Match eval.py slice sizes (eval.py uses batch_size=4 => 8/16/32 batches = 32/64/128 seqs)
        seqs_done = (b_idx + 1) * batch_size
        if seqs_done in (32, 64, 128):
            slices[f"{seqs_done}_seqs"] = round(cum_nll / (cum_bytes * math.log(2.0)), 4)

    dt = max(1e-6, time.perf_counter() - t0)
    model.chunker.max_chunks = orig_mc
    return {
        "full_bpb": round(cum_nll / (max(1, cum_bytes) * math.log(2.0)), 4),
        "slices": slices,
        "seqs_evaluated": n_batches * batch_size,
        "bytes_evaluated": cum_bytes,
        "mean_chunk_size": round(cum_csz / max(1, n_batches), 3),
        "overflow_frac": round(cum_ovf / max(1, n_batches), 4),
        "eval_bytes_per_sec": round(cum_bytes / dt, 0),
    }


def audit_dense_full_shard(
    model: DenseBPEModel,
    tok_path: str,
    expected_tokens: int,
    global_bpt: float,
    tokenizer: Tokenizer,
    batch_size: int = 8,
) -> Dict[str, Any]:
    toks = _load_token_array(tok_path, expected_tokens)
    L = model.cfg.seq_len
    n_seq = len(toks) // L
    seqs = toks[: n_seq * L].reshape(n_seq, L)

    cum_nll = 0.0
    cum_toks = 0
    cum_dec_bytes = 0
    slices_global: Dict[str, float] = {}
    slices_exact: Dict[str, float] = {}
    slices_bpt: Dict[str, float] = {}
    t0 = time.perf_counter()

    n_batches = n_seq // batch_size
    for b_idx in range(n_batches):
        batch_np = seqs[b_idx * batch_size : (b_idx + 1) * batch_size]
        x = mx.array(batch_np, dtype=mx.int32)
        logits = model(x)
        loss_sum = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="sum")
        mx.eval(loss_sum)

        cum_nll += float(loss_sum.item())
        cum_toks += batch_size * (L - 1)

        # Measure exact UTF-8 byte length of predicted tokens (indices 1..L-1) for true local BPT
        for row in batch_np:
            ids = row.tolist()
            full_b = len(tokenizer.decode(ids).encode("utf-8"))
            first_b = len(tokenizer.decode(ids[:1]).encode("utf-8"))
            cum_dec_bytes += max(1, full_b - first_b)

        seqs_done = (b_idx + 1) * batch_size
        if seqs_done in (32, 64, 128):
            k = f"{seqs_done}_seqs"
            slices_global[k] = round((cum_nll / cum_toks) / (global_bpt * math.log(2.0)), 4)
            slices_exact[k] = round(cum_nll / (cum_dec_bytes * math.log(2.0)), 4)
            slices_bpt[k] = round(cum_dec_bytes / cum_toks, 4)

    dt = max(1e-6, time.perf_counter() - t0)
    full_local_bpt = cum_dec_bytes / max(1, cum_toks)
    return {
        "full_bpb_global_bpt": round((cum_nll / max(1, cum_toks)) / (global_bpt * math.log(2.0)), 4),
        "full_bpb_exact_bytes": round(cum_nll / (max(1, cum_dec_bytes) * math.log(2.0)), 4),
        "global_bpt": round(global_bpt, 4),
        "decoded_full_bpt": round(full_local_bpt, 4),
        "slices_global_bpt": slices_global,
        "slices_exact_bytes": slices_exact,
        "slices_local_bpt": slices_bpt,
        "seqs_evaluated": n_batches * batch_size,
        "eval_bytes_per_sec": round(cum_dec_bytes / dt, 0),
    }


def _strip_single_trailing_space(prompt: str) -> str:
    if prompt.endswith(" ") and (not prompt.endswith("  ")) and (not prompt.endswith("\n ")):
        return prompt[:-1]
    return prompt


def eval_fair_algo_and_demos_dense(
    model: DenseBPEModel,
    tokenizer: Tokenizer,
    data_dir: Path,
    max_samples: int = 200,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"algo_space_fixed": {}, "demos_space_fixed": {}}

    for split_name in ("eval_algo_id", "eval_algo_ood"):
        pairs = json.loads((data_dir / f"{split_name}.json").read_text())[:max_samples]
        correct = 0
        per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}
        total_nll = 0.0
        total_ans_bytes = 0
        exact_prefix_hits = 0

        for item in pairs:
            raw_p = item["prompt"]
            p_clean = _strip_single_trailing_space(raw_p)
            sep = raw_p[len(p_clean) :]
            ans = item["answer"].strip()
            t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
            per_task[t_name]["total"] += 1

            pred = generate_dense_greedy(model, tokenizer, p_clean, max_new_tokens=12).strip()
            if pred == ans:
                correct += 1
                per_task[t_name]["correct"] += 1

            # Prefix-aligned conditional NLL of (sep + ans + "\n") given ("\n" + p_clean)
            p_ids = tokenizer.encode("\n" + p_clean).ids[-model.cfg.seq_len :]
            f_ids = tokenizer.encode("\n" + p_clean + sep + ans + "\n").ids[-model.cfg.seq_len :]
            if f_ids[: len(p_ids)] == p_ids:
                exact_prefix_hits += 1
                x = mx.array(f_ids, dtype=mx.int32)[None, :]
                logits = model(x)
                losses = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="none")[0]
                ans_nll = mx.sum(losses[len(p_ids) - 1 :])
                mx.eval(ans_nll)
                total_nll += float(ans_nll.item())
            else:
                def _nll(ids: List[int]) -> float:
                    x = mx.array(ids, dtype=mx.int32)[None, :]
                    val = nn.losses.cross_entropy(model(x)[:, :-1, :], x[:, 1:], reduction="sum")
                    mx.eval(val)
                    return float(val.item())
                total_nll += max(0.0, _nll(f_ids) - _nll(p_ids))
            total_ans_bytes += len((sep + ans + "\n").encode("utf-8"))

        n = max(1, len(pairs))
        out["algo_space_fixed"][split_name] = {
            "exact_match": round(correct / n, 4),
            "answer_bpb_aligned": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
            "prefix_aligned_frac": round(exact_prefix_hits / n, 4),
            "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
        }

    demo_prompts = [
        ("english", "The history of science shows that "),
        ("english_2", "In modern computer architecture, memory bandwidth "),
        ("python", "def fibonacci(n):\n    if "),
        ("python_2", "def binary_search(arr, target):\n    left, right = "),
    ]
    for tag, prompt in demo_prompts:
        p_clean = _strip_single_trailing_space(prompt)
        out["demos_space_fixed"][tag] = {
            "prompt_clean": p_clean,
            "greedy": generate_dense_greedy(model, tokenizer, p_clean, max_new_tokens=36, stop_char=""),
            "sampled": generate_dense_sampled(model, tokenizer, p_clean, max_new_tokens=36, temperature=0.7, top_p=0.9),
        }
    return out


def eval_aligned_answer_bpb_brec(model: BReCModel, data_dir: Path, max_samples: int = 200) -> Dict[str, float]:
    out = {}
    for split_name in ("eval_algo_id", "eval_algo_ood"):
        pairs = json.loads((data_dir / f"{split_name}.json").read_text())[:max_samples]
        total_nll = 0.0
        total_bytes = 0
        for item in pairs:
            raw_p = item["prompt"]
            p_clean = _strip_single_trailing_space(raw_p)
            sep = raw_p[len(p_clean) :]
            ans_part = (sep + item["answer"].strip() + "\n").encode("utf-8")
            full_raw = ("\n" + p_clean).encode("utf-8") + ans_part
            x = mx.array(list(full_raw[-model.cfg.seq_len :]), dtype=mx.int32)[None, :]
            logits, _ = model(x, num_loops=1, training=False)
            losses = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="none")[0]
            nll = mx.sum(losses[-len(ans_part) :])
            mx.eval(nll)
            total_nll += float(nll.item())
            total_bytes += len(ans_part)
        out[split_name] = round(total_nll / (max(1, total_bytes) * math.log(2.0)), 4)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    data_meta = json.loads((data_dir / "meta.json").read_text())
    tokenizer = Tokenizer.from_file(data_meta["tokenizer_path"])

    r4c_model, _, _ = _load_checkpoint(Path("runs/m6b_r4c_bytehash_v2c_250m"))
    b0_model, _, _ = _load_checkpoint(Path("runs/m6b_b0_base20m_250m"))
    b1_model, _, _ = _load_checkpoint(Path("runs/m6b_b1_base36m_250m"))

    print("====================================================================================")
    print("1. FULL-SHARD 100% EXACT-BYTE BPB AUDIT (4.19 MB val_edu & 4.19 MB val_code)")
    print("====================================================================================")
    for shard_name in ("val_edu", "val_code"):
        sh = data_meta["shards"][shard_name]
        print(f"\n--- Shard: {shard_name} ({sh['bytes']/1e6:.2f} MB | global BPT={sh['bytes_per_token']:.4f}) ---")
        r512 = audit_brec_full_shard(r4c_model, sh["byte_path"], max_chunks=512, batch_size=8)
        r640 = audit_brec_full_shard(r4c_model, sh["byte_path"], max_chunks=640, batch_size=8)
        b0_res = audit_dense_full_shard(b0_model, sh["tok_path"], sh["tokens"], sh["bytes_per_token"], tokenizer, batch_size=8)
        b1_res = audit_dense_full_shard(b1_model, sh["tok_path"], sh["tokens"], sh["bytes_per_token"], tokenizer, batch_size=8)

        print(
            f"  R4c (max_chunks=512) | FULL={r512['full_bpb']:.4f} | slices={r512['slices']} "
            f"| chunk_sz={r512['mean_chunk_size']:.2f} | overflow={r512['overflow_frac']*100:.1f}%"
        )
        print(
            f"  R4c (max_chunks=640) | FULL={r640['full_bpb']:.4f} | slices={r640['slices']} "
            f"| chunk_sz={r640['mean_chunk_size']:.2f} | overflow={r640['overflow_frac']*100:.1f}% "
            f"| delta_vs_512={r640['full_bpb'] - r512['full_bpb']:+.4f} BPB"
        )
        print(
            f"  B0  (Base-Fair-20M)  | FULL(global)={b0_res['full_bpb_global_bpt']:.4f} "
            f"| FULL(exact_dec)={b0_res['full_bpb_exact_bytes']:.4f} "
            f"| dec_BPT={b0_res['decoded_full_bpt']:.4f} | slice_BPTs={b0_res['slices_local_bpt']}"
        )
        print(
            f"    B0 slices (global BPT)={b0_res['slices_global_bpt']} | (exact decoded)={b0_res['slices_exact_bytes']}"
        )
        print(
            f"  B1  (Base-Fair-36M)  | FULL(global)={b1_res['full_bpb_global_bpt']:.4f} "
            f"| FULL(exact_dec)={b1_res['full_bpb_exact_bytes']:.4f} "
            f"| slice_exact={b1_res['slices_exact_bytes']}"
        )

    print("\n====================================================================================")
    print("2. FAIR BPE TRAILING-SPACE FIX AUDIT (200 ID + 200 OOD ALGO + 4 DEMO PROMPTS)")
    print("====================================================================================")
    r4c_aligned = eval_aligned_answer_bpb_brec(r4c_model, data_dir, max_samples=200)
    print(f"  R4c aligned Answer-Only BPB (incl. leading space): {r4c_aligned}")
    for tag, m in [("B0: Base-Fair-20M", b0_model), ("B1: Base-Fair-36M", b1_model)]:
        res = eval_fair_algo_and_demos_dense(m, tokenizer, data_dir, max_samples=200)
        print(f"\n  [{tag}] Space-Fixed Algo (200 ID / 200 OOD):")
        print(f"    ID : {res['algo_space_fixed']['eval_algo_id']}")
        print(f"    OOD: {res['algo_space_fixed']['eval_algo_ood']}")
        print(f"  [{tag}] Space-Fixed Sampled Generations:")
        for dtag, dval in res["demos_space_fixed"].items():
            s = dval["sampled"].replace("\n", "\\n")
            print(f"    {dtag:9s}: {s}")

    print("\n====================================================================================")
    print("3. EXACT FP16 KV-CACHE MEMORY FOOTPRINT (KB PER SEQUENCE AT 2KB / 8KB / 32KB CONTEXT)")
    print("====================================================================================")
    # KV bytes per position = 2 (K+V) * n_layers * n_kv_heads * d_head * 2 bytes (FP16)
    # Note: Byte SWA layers have FIXED O(1) ring buffer (W=64) independent of context length!
    configs = [
        ("B0: Base-Fair-20M (8L, 16k BPE, BPT=3.05)", 8, 2, 64, 1.0 / 3.0546, 0),
        ("B1: Base-Fair-36M (10L, 16k BPE, BPT=3.05)", 10, 2, 64, 1.0 / 3.0546, 0),
        ("R4c: ByteHash-v2c (4L Core + 3xW=64 SWA)", 4, 2, 64, 1.0 / 4.30, 3 * 2 * 2 * 64 * 64 * 2),
        ("V3-0 Candidate (8L d=384, Zero-Attn Byte Shell)", 8, 2, 64, 1.0 / 4.50, 0),
        ("V3-0 + 2:1 Shared-KV Core (4 KV Banks, Zero-Attn)", 4, 2, 64, 1.0 / 4.50, 0),
    ]
    print(f"  {'Architecture':50s} | {'2 KB ctx':>10s} | {'8 KB ctx':>10s} | {'32 KB ctx':>10s} | {'Ratio @32K':>10s}")
    print("  " + "-" * 102)
    b0_32k = None
    for name, n_l, n_kv, d_h, pos_per_byte, fixed_swa_bytes in configs:
        vals = []
        for ctx_b in (2048, 8192, 32768):
            pos = ctx_b * pos_per_byte
            kv_kb = (2 * n_l * n_kv * d_h * 2 * pos + fixed_swa_bytes) / 1024.0
            vals.append(kv_kb)
        if b0_32k is None:
            b0_32k = vals[2]
        ratio = vals[2] / b0_32k
        print(f"  {name:50s} | {vals[0]:8.1f}KB | {vals[1]:8.1f}KB | {vals[2]:8.1f}KB | {ratio:9.2f}x")


if __name__ == "__main__":
    main()
