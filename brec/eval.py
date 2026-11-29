"""
Evaluation, Exact Chain-Rule Answer-Only Algo BPB, Per-Task EM, & Self-Speculative Decoding (Milestone 6B).
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from .baselines import DenseBPEModel, get_dense_config
from .config import get_config
from .data import ByteShardDataset, TokenShardDataset
from .model import BReCModel

TASK_NAMES = {0: "mod_chain", 1: "multi_digit_add", 2: "var_trace"}


def _sample_top_p(logits_1d: mx.array, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_1d).item())
    probs = np.array(mx.softmax(logits_1d.astype(mx.float32) / temperature, axis=-1), dtype=np.float64)
    order = np.argsort(probs)[::-1]
    sorted_p = probs[order]
    cdf = np.cumsum(sorted_p)
    cutoff = int(np.searchsorted(cdf, top_p)) + 1
    keep_idx = order[: max(1, cutoff)]
    keep_p = probs[keep_idx]
    keep_p = keep_p / keep_p.sum()
    return int(rng.choice(keep_idx, p=keep_p))


def generate_brec_greedy(
    model: BReCModel,
    prompt_bytes: bytes,
    max_new_bytes: int = 32,
    num_loops: int = 4,
    halt_tol: Optional[float] = None,
    stop_byte: Optional[int] = 10,
) -> Tuple[bytes, Dict[str, float]]:
    seq = list(prompt_bytes)
    assert len(seq) >= 2, "Prompt must be at least 2 bytes."
    out_bytes: List[int] = []
    t0 = time.perf_counter()

    for _ in range(max_new_bytes):
        window = seq[-model.cfg.seq_len :]
        x = mx.array(window, dtype=mx.int32)[None, :]
        logits, _ = model(x, num_loops=num_loops, training=False, halt_tol=halt_tol)
        next_b = int(mx.argmax(logits[0, -1, :]).item())
        seq.append(next_b)
        out_bytes.append(next_b)
        if stop_byte is not None and next_b == stop_byte:
            break

    dt = max(1e-6, time.perf_counter() - t0)
    return bytes(out_bytes), {
        "passes": float(len(out_bytes)),
        "bytes_generated": float(len(out_bytes)),
        "bytes_per_pass": 1.0,
        "bytes_per_sec": len(out_bytes) / dt,
    }


def generate_brec_sampled(
    model: BReCModel,
    prompt_bytes: bytes,
    max_new_bytes: int = 128,
    num_loops: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> bytes:
    rng = np.random.default_rng(seed)
    seq = list(prompt_bytes)
    out_bytes: List[int] = []
    for _ in range(max_new_bytes):
        x = mx.array(seq[-model.cfg.seq_len :], dtype=mx.int32)[None, :]
        logits, _ = model(x, num_loops=num_loops, training=False)
        next_b = _sample_top_p(logits[0, -1, :], temperature, top_p, rng)
        seq.append(next_b)
        out_bytes.append(next_b)
    return bytes(out_bytes)


def generate_brec_speculative(
    model: BReCModel,
    prompt_bytes: bytes,
    max_new_bytes: int = 32,
    num_loops: int = 4,
    halt_tol: Optional[float] = None,
    stop_byte: Optional[int] = 10,
) -> Tuple[bytes, Dict[str, float]]:
    """100% Lossless Self-Speculative Multi-Byte Decoding using Soft-MTP heads."""
    seq = list(prompt_bytes)
    assert len(seq) >= 2, "Prompt must be at least 2 bytes."
    K = len(model.mtp_heads)
    if K == 0:
        return generate_brec_greedy(model, prompt_bytes, max_new_bytes, num_loops, halt_tol, stop_byte)

    out_bytes: List[int] = []
    passes = 0
    t0 = time.perf_counter()
    W_T = model.byte_emb.weight.T

    def _forward_last_and_draft(cur_seq: List[int]):
        nonlocal passes
        window = cur_seq[-model.cfg.seq_len :]
        x = mx.array(window, dtype=mx.int32)[None, :]
        ntp_h, mtp_hs, _ = model.forward_hidden(x, num_loops=num_loops, training=False, halt_tol=halt_tol)
        passes += 1
        return ntp_h, mtp_hs

    ntp_h, mtp_hs = _forward_last_and_draft(seq)
    next_b = int(mx.argmax(ntp_h[0, -1, :] @ W_T).item())
    drafts = [int(mx.argmax(h_k[0, -1, :] @ W_T).item()) for h_k in mtp_hs]

    seq.append(next_b)
    out_bytes.append(next_b)
    if stop_byte is not None and next_b == stop_byte:
        dt = max(1e-6, time.perf_counter() - t0)
        return bytes(out_bytes), {
            "passes": float(passes),
            "bytes_generated": float(len(out_bytes)),
            "bytes_per_pass": len(out_bytes) / max(1, passes),
            "bytes_per_sec": len(out_bytes) / dt,
        }

    while len(out_bytes) < max_new_bytes:
        remaining = max_new_bytes - len(out_bytes)
        k_use = min(K, remaining)
        if len(seq) + k_use > model.cfg.seq_len:
            ntp_h, mtp_hs = _forward_last_and_draft(seq)
            nb = int(mx.argmax(ntp_h[0, -1, :] @ W_T).item())
            seq.append(nb)
            out_bytes.append(nb)
            if stop_byte is not None and nb == stop_byte:
                break
            continue

        cand = drafts[:k_use]
        trial_seq = seq + cand
        ntp_h, mtp_hs = _forward_last_and_draft(trial_seq)

        base_pos = len(seq) - 1
        verify_h = ntp_h[0, base_pos : base_pos + k_use + 1, :]
        verify_preds = [int(v) for v in mx.argmax(verify_h @ W_T, axis=-1).tolist()]

        stopped = False
        for j in range(k_use):
            pred_j = verify_preds[j]
            seq.append(pred_j)
            out_bytes.append(pred_j)
            if stop_byte is not None and pred_j == stop_byte:
                stopped = True
                break
            if pred_j != cand[j]:
                drafts = [int(mx.argmax(h_k[0, base_pos + j, :] @ W_T).item()) for h_k in mtp_hs]
                break
        else:
            if len(out_bytes) < max_new_bytes:
                bonus = verify_preds[k_use]
                seq.append(bonus)
                out_bytes.append(bonus)
                if stop_byte is not None and bonus == stop_byte:
                    stopped = True
            drafts = [int(mx.argmax(h_k[0, base_pos + k_use, :] @ W_T).item()) for h_k in mtp_hs]

        if stopped:
            break

    dt = max(1e-6, time.perf_counter() - t0)
    return bytes(out_bytes), {
        "passes": float(passes),
        "bytes_generated": float(len(out_bytes)),
        "bytes_per_pass": len(out_bytes) / max(1, passes),
        "bytes_per_sec": len(out_bytes) / dt,
    }


def generate_dense_greedy(
    model: DenseBPEModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 16,
    stop_char: str = "\n",
) -> str:
    ids = tokenizer.encode(prompt).ids
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        x = mx.array(ids[-model.cfg.seq_len :], dtype=mx.int32)[None, :]
        logits = model(x)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        ids.append(nxt)
        gen_ids.append(nxt)
        decoded = tokenizer.decode(gen_ids)
        if stop_char and stop_char in decoded:
            return decoded.split(stop_char)[0]
    return tokenizer.decode(gen_ids)


def generate_dense_sampled(
    model: DenseBPEModel,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
) -> str:
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt).ids
    gen_ids: List[int] = []
    for _ in range(max_new_tokens):
        x = mx.array(ids[-model.cfg.seq_len :], dtype=mx.int32)[None, :]
        logits = model(x)
        nxt = _sample_top_p(logits[0, -1, :], temperature, top_p, rng)
        ids.append(nxt)
        gen_ids.append(nxt)
    return tokenizer.decode(gen_ids)


def eval_brec_bpb_and_shared_kv(
    model: BReCModel,
    val_bin: str,
    num_loops: int = 1,
    batch_size: int = 4,
    max_batches: int = 32,
) -> Dict[str, float]:
    ds = ByteShardDataset(val_bin, model.cfg.seq_len, seed=0)
    full_bpbs: List[float] = []
    shared_bpbs: List[float] = []
    chunk_szs: List[float] = []

    for batch in ds.iter_eval_batches(batch_size, max_batches=max_batches):
        targets = batch[:, 1:]
        ntp_h, _, info = model.forward_hidden(batch, num_loops=num_loops, training=False, return_final_kv=(num_loops > 1))
        logits_full = ntp_h[:, :-1, :] @ model.byte_emb.weight.T
        loss_full = nn.losses.cross_entropy(logits_full, targets, reduction="mean")

        if num_loops > 1:
            final_kv = info["core_stats"]["final_kv"]
            ntp_h_sh, _, _ = model.forward_hidden(batch, num_loops=num_loops, training=False, kv_override=final_kv)
            logits_sh = ntp_h_sh[:, :-1, :] @ model.byte_emb.weight.T
            loss_sh = nn.losses.cross_entropy(logits_sh, targets, reduction="mean")
        else:
            loss_sh = loss_full

        mx.eval(loss_full, loss_sh, info["chunk_aux"]["mean_chunk_size"])
        full_bpbs.append(float(loss_full.item()) / math.log(2.0))
        shared_bpbs.append(float(loss_sh.item()) / math.log(2.0))
        chunk_szs.append(float(info["chunk_aux"]["mean_chunk_size"].item()))

    return {
        "full_kv_bpb": sum(full_bpbs) / max(1, len(full_bpbs)),
        "shared_kv_bpb": sum(shared_bpbs) / max(1, len(shared_bpbs)),
        "mean_chunk_size": sum(chunk_szs) / max(1, len(chunk_szs)),
    }


def eval_core_activity_diagnostics(model: BReCModel, val_bin: str, default_R: int = 1) -> Dict[str, float]:
    ds = ByteShardDataset(val_bin, model.cfg.seq_len, seed=0)
    batch = next(ds.iter_eval_batches(2, max_batches=1))
    l_r0, _ = model(batch, num_loops=0, training=False)
    l_def, info = model(batch, num_loops=default_R, training=False)
    mx.eval(l_r0, l_def, info["core_stats"]["spectral_radius"], info["core_stats"]["final_drift"])
    out = {
        f"mean_abs_logit_diff_R0_vs_R{default_R}": float(mx.mean(mx.abs(l_def - l_r0)).item()),
        "spectral_radius": float(info["core_stats"]["spectral_radius"].item()),
        f"final_drift_R{default_R}": float(info["core_stats"]["final_drift"].item()),
    }
    if info.get("mem_aux") is not None:
        mx.eval(info["mem_aux"]["gate_mean"])
        out["mem_gate_mean"] = float(info["mem_aux"]["gate_mean"].item())
        if "dec_gate_mean" in info["mem_aux"]:
            mx.eval(info["mem_aux"]["dec_gate_mean"])
            out["dec_gate_mean"] = float(info["mem_aux"]["dec_gate_mean"].item())
    return out


def eval_algo_answer_bpb(
    model,
    arch: str,
    eval_pairs: List[Dict[str, Any]],
    num_loops: int = 1,
    tokenizer: Optional[Tokenizer] = None,
) -> float:
    """
    Exact chain-rule conditional Answer-Only BPB:
        bits_per_answer_byte = (NLL("\n" + prompt + answer + "\n") - NLL("\n" + prompt)) / (answer_bytes * ln(2))
    Tokenizer-invariant and immune to OOD prompt-length surprise.
    """
    total_nll = 0.0
    total_ans_bytes = 0

    for item in eval_pairs:
        prompt = item["prompt"]
        ans = item["answer"].strip() + "\n"
        ans_b = len(ans.encode("utf-8"))
        total_ans_bytes += ans_b

        if arch == "brec":
            p_raw = ("\n" + prompt).encode("utf-8")
            f_raw = ("\n" + prompt + ans).encode("utf-8")
            x = mx.array(list(f_raw[-model.cfg.seq_len :]), dtype=mx.int32)[None, :]
            logits, _ = model(x, num_loops=num_loops, training=False)
            losses = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="none")[0]
            ans_start = max(0, len(f_raw) - len(p_raw))
            nll_val = mx.sum(losses[-ans_start:])
            mx.eval(nll_val)
            total_nll += float(nll_val.item())
        else:
            assert tokenizer is not None
            p_ids = tokenizer.encode("\n" + prompt).ids[-model.cfg.seq_len :]
            f_ids = tokenizer.encode("\n" + prompt + ans).ids[-model.cfg.seq_len :]

            def _seq_nll(ids: List[int]) -> float:
                if len(ids) < 2:
                    return 0.0
                x = mx.array(ids, dtype=mx.int32)[None, :]
                logits = model(x)
                val = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="sum")
                mx.eval(val)
                return float(val.item())

            total_nll += max(0.0, _seq_nll(f_ids) - _seq_nll(p_ids))

    return round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4)


def eval_algorithmic_exact_match(
    model,
    arch: str,
    eval_pairs: List[Dict[str, Any]],
    num_loops: int = 1,
    tokenizer: Optional[Tokenizer] = None,
    use_speculative: bool = True,
) -> Dict[str, Any]:
    correct = 0
    total_bpp = 0.0
    per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}

    for item in eval_pairs:
        prompt = item["prompt"]
        target = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        if t_name not in per_task:
            per_task[t_name] = {"correct": 0, "total": 0}
        per_task[t_name]["total"] += 1

        if arch == "brec":
            fn = generate_brec_speculative if use_speculative else generate_brec_greedy
            out_b, st = fn(model, prompt.encode("utf-8"), max_new_bytes=16, num_loops=num_loops, stop_byte=10)
            pred = out_b.decode("utf-8", errors="ignore").split("\n")[0].strip()
            total_bpp += st["bytes_per_pass"]
        else:
            assert tokenizer is not None
            pred = generate_dense_greedy(model, tokenizer, prompt, max_new_tokens=12).strip()
            total_bpp += 1.0

        if pred == target:
            correct += 1
            per_task[t_name]["correct"] += 1

    n = max(1, len(eval_pairs))
    by_task_acc = {
        k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items() if v["total"] > 0
    }
    ans_bpb = eval_algo_answer_bpb(model, arch, eval_pairs, num_loops=num_loops, tokenizer=tokenizer)
    return {
        "exact_match": round(correct / n, 4),
        "answer_bpb": ans_bpb,
        "correct": float(correct),
        "total": float(len(eval_pairs)),
        "by_task": by_task_acc,
        "avg_bytes_per_pass": round(total_bpp / n, 4),
    }


def _resolve_tokenizer_path(data_dir: Path, data_meta: Dict[str, Any]) -> Path:
    if "tokenizer_path" in data_meta and Path(data_meta["tokenizer_path"]).exists():
        return Path(data_meta["tokenizer_path"])
    for cand in ("bpe_16k.json", "bpe_4k.json"):
        if (data_dir / cand).exists():
            return data_dir / cand
    matches = list(data_dir.glob("*.json"))
    raise FileNotFoundError(f"No tokenizer JSON found in {data_dir} (saw {matches})")


def main():
    p = argparse.ArgumentParser(description="Evaluate BReC / ByteHash-HNet or Dense BPE checkpoint")
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--ckpt-name", type=str, default="model.safetensors")
    p.add_argument("--out-name", type=str, default="eval_report.json")
    p.add_argument("--loops", type=str, default="1")
    p.add_argument("--max-algo-samples", type=int, default=200)
    p.add_argument("--max-bpb-batches", type=int, default=32)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    run_meta = json.loads((run_dir / "run_meta.json").read_text())
    data_meta = json.loads((data_dir / "meta.json").read_text())

    arch = run_meta["arch"]
    preset = run_meta["preset"]

    if arch == "brec":
        cfg = get_config(preset)
        if run_meta.get("plain_loop", False):
            cfg.use_parcae_arloop = False
        if "seq_len" in run_meta:
            cfg.seq_len = int(run_meta["seq_len"])
        if "mtp_heads" in run_meta:
            cfg.mtp_heads = int(run_meta["mtp_heads"])
        if run_meta.get("fixed_loops") is not None:
            cfg.default_eval_depth = int(run_meta["fixed_loops"])
        model = BReCModel(cfg)
    else:
        cfg = get_dense_config(preset)
        if "seq_len" in run_meta:
            cfg.seq_len = int(run_meta["seq_len"])
        if "vocab_size" in run_meta:
            cfg.vocab_size = int(run_meta["vocab_size"])
        if "mtp_heads" in run_meta:
            cfg.mtp_heads = int(run_meta["mtp_heads"])
        model = DenseBPEModel(cfg)

    if run_meta.get("use_bf16", False):
        model.set_dtype(mx.bfloat16)
    ckpt_path = run_dir / args.ckpt_name
    model.load_weights(str(ckpt_path))
    mx.eval(model.parameters())

    report: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "ckpt_name": args.ckpt_name,
        "arch": arch,
        "preset": preset,
        "bpb": {},
        "algo": {},
    }
    tokenizer = Tokenizer.from_file(str(_resolve_tokenizer_path(data_dir, data_meta))) if arch == "dense" else None

    eval_R = int(run_meta["fixed_loops"]) if run_meta.get("fixed_loops") is not None else (
        cfg.default_eval_depth if arch == "brec" else 1
    )
    diag_shard = "val_code" if "val_code" in data_meta["shards"] else "val_algo_id"
    if arch == "brec" and diag_shard in data_meta["shards"]:
        report["core_activity"] = eval_core_activity_diagnostics(
            model, data_meta["shards"][diag_shard]["byte_path"], default_R=eval_R
        )

    for shard_name in ("val_edu", "val_code", "val_algo_id", "val_algo_ood"):
        if shard_name not in data_meta["shards"]:
            continue
        sh = data_meta["shards"][shard_name]
        if arch == "brec":
            report["bpb"][shard_name] = eval_brec_bpb_and_shared_kv(
                model, sh["byte_path"], num_loops=eval_R, max_batches=args.max_bpb_batches
            )
        else:
            ds = TokenShardDataset(sh["tok_path"], cfg.seq_len, sh["bytes_per_token"], seed=0)
            bpbs = []
            for batch in ds.iter_eval_batches(4, max_batches=args.max_bpb_batches):
                _, m = model.compute_loss(batch, bytes_per_token=sh["bytes_per_token"])
                mx.eval(m["bpb"])
                bpbs.append(float(m["bpb"].item()))
            report["bpb"][shard_name] = {"full_kv_bpb": sum(bpbs) / max(1, len(bpbs))}

    loop_list = [int(x) for x in args.loops.split(",")] if arch == "brec" else [1]
    for split_name in ("eval_algo_id", "eval_algo_ood"):
        fp = data_dir / f"{split_name}.json"
        if not fp.exists():
            continue
        pairs = json.loads(fp.read_text())[: args.max_algo_samples]
        report["algo"][split_name] = {}
        for R in loop_list:
            report["algo"][split_name][f"R={R}"] = eval_algorithmic_exact_match(
                model, arch, pairs, num_loops=R, tokenizer=tokenizer, use_speculative=True
            )

    if "val_code" in data_meta["shards"]:
        demo_prompts = [
            ("english", "The history of science shows that "),
            ("english_2", "In modern computer architecture, memory bandwidth "),
            ("python", "def fibonacci(n):\n    if "),
            ("python_2", "def binary_search(arr, target):\n    left, right = "),
        ]
        report["demo_generations"] = {}
        for tag, prompt in demo_prompts:
            if arch == "brec":
                out_b, st = generate_brec_speculative(
                    model, prompt.encode("utf-8"), max_new_bytes=128, num_loops=eval_R, stop_byte=None
                )
                out_s = generate_brec_sampled(
                    model, prompt.encode("utf-8"), max_new_bytes=128, num_loops=eval_R, temperature=0.7, top_p=0.9
                )
                report["demo_generations"][tag] = {
                    "prompt": prompt,
                    "greedy_output": out_b.decode("utf-8", errors="replace"),
                    "sampled_output": out_s.decode("utf-8", errors="replace"),
                    "speculative_stats": st,
                }
            else:
                report["demo_generations"][tag] = {
                    "prompt": prompt,
                    "greedy_output": generate_dense_greedy(model, tokenizer, prompt, max_new_tokens=40, stop_char=""),
                    "sampled_output": generate_dense_sampled(
                        model, tokenizer, prompt, max_new_tokens=40, temperature=0.7, top_p=0.9
                    ),
                }

    print(json.dumps(report, indent=2))
    (run_dir / args.out_name).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
