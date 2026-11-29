"""
100% Offline Pure Algorithmic Depth-Extrapolation Dataset Builder for Gate A (~3 seconds).
Trains on 3-4 step chains & 3-4 digit addition; tests zero-shot on 6-9 step chains & 6-8 digit addition.
"""
import argparse
import json
import random
from pathlib import Path

from brec.data import encode_shard_to_tokens, train_bpe_tokenizer
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace, generate_algorithmic_corpus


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
    p.add_argument("--out-dir", type=str, default="data/algo_10mb")
    p.add_argument("--train-mb", type=float, default=10.0)
    p.add_argument("--vocab-size", type=int, default=4096)
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_bytes = int(args.train_mb * 1024 * 1024)

    print(f"Generating {args.train_mb:.1f} MB pure algorithmic corpus (3-4 hop train, 6-9 hop OOD)...")
    train_raw = generate_algorithmic_corpus(max(50000, target_bytes // 25), difficulty="train", seed=42)[:target_bytes]
    val_id_raw = generate_algorithmic_corpus(15000, difficulty="train", seed=777)
    val_ood_raw = generate_algorithmic_corpus(15000, difficulty="ood", seed=999)

    train_bin = out / "train.bin"
    val_id_bin = out / "val_algo_id.bin"
    val_ood_bin = out / "val_algo_ood.bin"
    train_bin.write_bytes(train_raw)
    val_id_bin.write_bytes(val_id_raw)
    val_ood_bin.write_bytes(val_ood_raw)

    (out / "eval_algo_id.json").write_text(json.dumps(build_algo_eval_pairs(200, "train", seed=1234), indent=2))
    (out / "eval_algo_ood.json").write_text(json.dumps(build_algo_eval_pairs(200, "ood", seed=5678), indent=2))

    tok_path = out / "bpe_4k.json"
    train_bpe_tokenizer(str(train_bin), str(tok_path), vocab_size=args.vocab_size)

    meta = {"vocab_size": args.vocab_size, "tokenizer_path": str(tok_path), "shards": {}}
    for name, bp in [("train", train_bin), ("val_algo_id", val_id_bin), ("val_algo_ood", val_ood_bin)]:
        tp = out / f"{name}.tok.bin"
        nb, nt, bpt = encode_shard_to_tokens(str(bp), str(tok_path), str(tp))
        meta["shards"][name] = {
            "byte_path": str(bp),
            "tok_path": str(tp),
            "bytes": nb,
            "tokens": nt,
            "bytes_per_token": round(bpt, 4),
        }
        print(f"  {name:14s} | {nb/1e6:6.2f} MB | {nt/1e6:6.2f}M toks | {bpt:.3f} bytes/tok")

    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved Gate A metadata to {out / 'meta.json'}")


if __name__ == "__main__":
    main()
