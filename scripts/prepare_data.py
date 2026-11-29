"""
Curated Byte-Identical Dataset Builder (FineWeb-Edu + CodeParrot-Clean + Algorithmic Extrapolation).
Writes 16KB-interleaved raw UTF-8 .bin shards for BReC-v1, trains a matched 16k BPE tokenizer,
writes paired uint16 .tok.bin shards + meta.json, AND exports exact-match JSON eval suites (ID vs OOD).

Example:
  .venv/bin/python scripts/prepare_data.py --out-dir data/mix_50mb --train-mb 50 --val-mb 2
"""
import argparse
import json
import random
from pathlib import Path
from typing import List, Tuple
from datasets import load_dataset

from brec.data import encode_shard_to_tokens, train_bpe_tokenizer
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace, generate_algorithmic_corpus


def stream_hf_text(dataset_name: str, config_name: str | None, split: str, field: str, target_bytes: int) -> bytes:
    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    buf = bytearray()
    for row in ds:
        txt = row.get(field, "")
        if not txt:
            continue
        encoded = (txt.strip() + "\n\n").encode("utf-8", errors="ignore")
        buf.extend(encoded)
        if len(buf) >= target_bytes:
            break
    return bytes(buf[:target_bytes])


def stream_ungated_code(target_bytes: int) -> bytes:
    """Streams real ungated Python code from Hugging Face with automatic fallback."""
    candidates: List[Tuple[str, str | None, str, str]] = [
        ("codeparrot/codeparrot-clean", None, "train", "content"),
        ("Nan-Do/code-search-net-python", None, "train", "code"),
    ]
    last_err = None
    for name, cfg, split, field in candidates:
        try:
            print(f"Streaming Python/Code from {name} ({target_bytes/1e6:.1f} MB)...", flush=True)
            return stream_hf_text(name, cfg, split, field, target_bytes)
        except Exception as e:
            print(f"  [fallback] {name} failed ({type(e).__name__}: {e})", flush=True)
            last_err = e
    raise RuntimeError(f"All ungated code datasets failed. Last error: {last_err}")


def interleave_blocks(blobs: List[bytes], block_size: int = 16384) -> bytes:
    """Round-robin 16KB block interleaving so every slice & BPE trainer sees all domains evenly."""
    out = bytearray()
    offsets = [0] * len(blobs)
    active = True
    while active:
        active = False
        for i, b in enumerate(blobs):
            pos = offsets[i]
            if pos < len(b):
                end = min(pos + block_size, len(b))
                out.extend(b[pos:end])
                offsets[i] = end
                active = True
    return bytes(out)


def build_algo_eval_pairs(n_samples: int, difficulty: str, seed: int):
    rng = random.Random(seed)
    pairs = []
    for _ in range(n_samples):
        task = rng.randint(0, 2)
        if difficulty == "train":
            steps = rng.randint(3, 4)
            digits = rng.randint(3, 4)
        else:
            steps = rng.randint(6, 9)
            digits = rng.randint(6, 8)
        if task == 0:
            p, a = gen_mod_chain(rng, steps)
        elif task == 1:
            p, a = gen_multi_digit_add(rng, digits)
        else:
            p, a = gen_var_trace(rng, steps)
        pairs.append({"prompt": p, "answer": a, "task": task})
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/mix_50mb")
    p.add_argument("--train-mb", type=float, default=50.0)
    p.add_argument("--val-mb", type=float, default=2.0)
    p.add_argument("--vocab-size", type=int, default=16384)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_bytes = int(args.train_mb * 1024 * 1024)
    val_bytes = int(args.val_mb * 1024 * 1024)

    # Curated mix: 55% FineWeb-Edu, 30% Code (codeparrot-clean), 15% Algorithmic Synth
    edu_target = int((train_bytes + val_bytes) * 0.55)
    code_target = int((train_bytes + val_bytes) * 0.30)
    algo_train_bytes = int(train_bytes * 0.15)

    print(f"Streaming FineWeb-Edu ({edu_target/1e6:.1f} MB)...", flush=True)
    edu_raw = stream_hf_text("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", edu_target)

    code_raw = stream_ungated_code(code_target)

    print("Generating Algorithmic Train (3-4 hops), Val-ID (3-4 hops), & Val-OOD (6-9 hops)...", flush=True)
    algo_train = generate_algorithmic_corpus(max(5000, algo_train_bytes // 30), difficulty="train", seed=42)[:algo_train_bytes]
    algo_val_id = generate_algorithmic_corpus(15000, difficulty="train", seed=777)
    algo_val_ood = generate_algorithmic_corpus(15000, difficulty="ood", seed=999)

    edu_split = int(len(edu_raw) * (train_bytes / (train_bytes + val_bytes)))
    code_split = int(len(code_raw) * (train_bytes / (train_bytes + val_bytes)))

    train_bin = out / "train.bin"
    val_edu_bin = out / "val_edu.bin"
    val_code_bin = out / "val_code.bin"
    val_algo_id_bin = out / "val_algo_id.bin"
    val_algo_ood_bin = out / "val_algo_ood.bin"

    train_bin.write_bytes(interleave_blocks([edu_raw[:edu_split], code_raw[:code_split], algo_train], block_size=16384))
    val_edu_bin.write_bytes(edu_raw[edu_split:])
    val_code_bin.write_bytes(code_raw[code_split:])
    val_algo_id_bin.write_bytes(algo_val_id)
    val_algo_ood_bin.write_bytes(algo_val_ood)

    # Structured exact-match JSON suites (200 ID + 200 OOD problems)
    (out / "eval_algo_id.json").write_text(json.dumps(build_algo_eval_pairs(200, "train", seed=1234), indent=2))
    (out / "eval_algo_ood.json").write_text(json.dumps(build_algo_eval_pairs(200, "ood", seed=5678), indent=2))

    tok_path = out / "bpe_16k.json"
    print(f"Training {args.vocab_size}-vocab BPE tokenizer on {train_bin}...", flush=True)
    train_bpe_tokenizer(str(train_bin), str(tok_path), vocab_size=args.vocab_size)

    meta = {"vocab_size": args.vocab_size, "shards": {}}
    for name, bp in [
        ("train", train_bin),
        ("val_edu", val_edu_bin),
        ("val_code", val_code_bin),
        ("val_algo_id", val_algo_id_bin),
        ("val_algo_ood", val_algo_ood_bin),
    ]:
        tp = out / f"{name}.tok.bin"
        nb, nt, bpt = encode_shard_to_tokens(str(bp), str(tok_path), str(tp))
        meta["shards"][name] = {
            "byte_path": str(bp),
            "tok_path": str(tp),
            "bytes": nb,
            "tokens": nt,
            "bytes_per_token": round(bpt, 4),
        }
        print(f"  {name:14s} | {nb/1e6:6.2f} MB | {nt/1e6:6.2f}M toks | {bpt:.3f} bytes/tok", flush=True)

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved dataset metadata to {out / 'meta.json'}", flush=True)


if __name__ == "__main__":
    main()
