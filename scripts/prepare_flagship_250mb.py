"""
Milestone 6B Strictly Disjoint 250 MB Flagship Dataset Builder (Low-RAM Streaming):
  - Train (250 MiB = 262.14 MB): 55% FineWeb-Edu, 30% CodeParrot-Clean, 15% Algorithmic Extrapolation
    interleaved in clean 320 KB rounds (11x16KB Edu, 6x16KB Code, 3x16KB Algo).
  - Strictly disjoint held-out validation: 4 MiB val_edu, 4 MiB val_code, 2 MiB val_algo_id, 2 MiB val_algo_ood.
  - 200 unseen ID + 200 unseen OOD algorithmic exact-match pairs.
  - Low-RAM chunked BPE encoding (16 MB chunks via brec.data.encode_shard_to_tokens for 100% dtype parity).
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

from brec.data import encode_shard_to_tokens, train_bpe_tokenizer
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace, generate_algorithmic_corpus


def _build_algo_eval_pairs(n_samples: int, difficulty: str, seed: int):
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


def _stream_hf_to_val_and_train(
    dataset_name: str,
    config_name: str,
    text_field: str,
    val_path: Path,
    val_bytes: int,
    train_path: Path,
    train_bytes: int,
):
    print(f"Streaming {dataset_name} ({val_bytes/1e6:.1f} MB val + {train_bytes/1e6:.1f} MB train, strictly disjoint)...")
    ds = load_dataset(dataset_name, config_name, split="train", streaming=True) if config_name else load_dataset(
        dataset_name, split="train", streaming=True
    )

    val_written = 0
    tr_written = 0
    with open(val_path, "wb") as fv, open(train_path, "wb") as ft:
        for row in ds:
            txt = row.get(text_field, "")
            if not txt:
                continue
            raw = (txt.strip() + "\n\n").encode("utf-8", errors="ignore")
            if val_written < val_bytes:
                need = val_bytes - val_written
                fv.write(raw[:need])
                val_written += min(len(raw), need)
                continue
            if tr_written < train_bytes:
                need = train_bytes - tr_written
                ft.write(raw[:need])
                tr_written += min(len(raw), need)
            if tr_written >= train_bytes:
                break
    print(f"  Done {dataset_name}: val={val_written/1e6:.2f} MB | train={tr_written/1e6:.2f} MB")


def _interleave_train_shards(edu_tmp: Path, code_tmp: Path, algo_tmp: Path, out_train: Path):
    """Interleave 55% Edu (11x16KB), 30% Code (6x16KB), 15% Algo (3x16KB) in 320KB rounds."""
    unit = 16 * 1024
    with open(edu_tmp, "rb") as fe, open(code_tmp, "rb") as fc, open(algo_tmp, "rb") as fa, open(out_train, "wb") as fo:
        while True:
            b_e = fe.read(11 * unit)
            b_c = fc.read(6 * unit)
            b_a = fa.read(3 * unit)
            if not (b_e or b_c or b_a):
                break
            if b_e:
                fo.write(b_e)
            if b_c:
                fo.write(b_c)
            if b_a:
                fo.write(b_a)


def _chunked_encode_shard(byte_path: Path, tok_path: Path, out_tok_path: Path, chunk_mb: int = 16):
    """Low-RAM streaming wrapper around brec.data.encode_shard_to_tokens (100% dtype-compatible)."""
    chunk_bytes = chunk_mb * 1024 * 1024
    tmp_in = out_tok_path.with_suffix(".tmp_in.bin")
    tmp_out = out_tok_path.with_suffix(".tmp_out.tok.bin")

    total_b = 0
    total_t = 0
    with open(byte_path, "rb") as fin, open(out_tok_path, "wb") as fout:
        while True:
            buf = fin.read(chunk_bytes)
            if not buf:
                break
            # Extend to next newline to avoid splitting UTF-8 characters mid-sequence
            extra = fin.readline()
            if extra:
                buf = buf + extra
            tmp_in.write_bytes(buf)
            nb, nt, _ = encode_shard_to_tokens(str(tmp_in), str(tok_path), str(tmp_out))
            fout.write(tmp_out.read_bytes())
            total_b += nb
            total_t += nt

    if tmp_in.exists():
        tmp_in.unlink()
    if tmp_out.exists():
        tmp_out.unlink()
    bpt = total_b / max(1, total_t)
    return total_b, total_t, bpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/mix_250mb")
    p.add_argument("--train-mb", type=float, default=250.0)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if meta_path.exists() and (not args.force):
        print(f"Dataset already exists at {meta_path} (pass --force to rebuild).")
        return

    total_train_bytes = int(args.train_mb * 1024 * 1024)
    edu_train_bytes = int(total_train_bytes * 0.55)
    code_train_bytes = int(total_train_bytes * 0.30)
    algo_train_bytes = total_train_bytes - edu_train_bytes - code_train_bytes

    val_edu_bin = out / "val_edu.bin"
    val_code_bin = out / "val_code.bin"
    val_aid_bin = out / "val_algo_id.bin"
    val_aood_bin = out / "val_algo_ood.bin"
    train_bin = out / "train.bin"

    tmp_edu = out / "_tmp_edu.bin"
    tmp_code = out / "_tmp_code.bin"
    tmp_algo = out / "_tmp_algo.bin"

    _stream_hf_to_val_and_train(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        "text",
        val_edu_bin,
        4 * 1024 * 1024,
        tmp_edu,
        edu_train_bytes,
    )
    _stream_hf_to_val_and_train(
        "codeparrot/codeparrot-clean",
        "",
        "content",
        val_code_bin,
        4 * 1024 * 1024,
        tmp_code,
        code_train_bytes,
    )

    print(f"Generating {algo_train_bytes/1e6:.2f} MB algorithmic train + 4 MB val shards...")
    algo_chunks = []
    got = 0
    s_idx = 42
    while got < algo_train_bytes:
        raw = generate_algorithmic_corpus(40000, difficulty="train", seed=s_idx)
        algo_chunks.append(raw)
        got += len(raw)
        s_idx += 1
    tmp_algo.write_bytes(b"".join(algo_chunks)[:algo_train_bytes])
    del algo_chunks

    val_aid_bin.write_bytes(generate_algorithmic_corpus(75000, difficulty="train", seed=777)[: 2 * 1024 * 1024])
    val_aood_bin.write_bytes(generate_algorithmic_corpus(50000, difficulty="ood", seed=999)[: 2 * 1024 * 1024])

    (out / "eval_algo_id.json").write_text(json.dumps(_build_algo_eval_pairs(200, "train", seed=1234), indent=2))
    (out / "eval_algo_ood.json").write_text(json.dumps(_build_algo_eval_pairs(200, "ood", seed=5678), indent=2))

    print("Interleaving 250 MiB train shard (55% Edu / 30% Code / 15% Algo)...")
    _interleave_train_shards(tmp_edu, tmp_code, tmp_algo, train_bin)
    tmp_edu.unlink()
    tmp_code.unlink()
    tmp_algo.unlink()

    # Train 16k BPE tokenizer on 64 MiB balanced prefix of train.bin for fast low-RAM training
    tok_path = out / "bpe_16k.json"
    tmp_tok_src = out / "_tmp_tok_64mb.bin"
    with open(train_bin, "rb") as f:
        tmp_tok_src.write_bytes(f.read(64 * 1024 * 1024))
    print(f"Training {args.vocab_size}-vocab BPE tokenizer on 64 MiB balanced sample...")
    train_bpe_tokenizer(str(tmp_tok_src), str(tok_path), vocab_size=args.vocab_size)
    tmp_tok_src.unlink()

    meta = {"vocab_size": args.vocab_size, "tokenizer_path": str(tok_path), "shards": {}}
    for name, bp in [
        ("train", train_bin),
        ("val_edu", val_edu_bin),
        ("val_code", val_code_bin),
        ("val_algo_id", val_aid_bin),
        ("val_algo_ood", val_aood_bin),
    ]:
        tp = out / f"{name}.tok.bin"
        nb, nt, bpt = _chunked_encode_shard(bp, tok_path, tp, chunk_mb=16)
        meta["shards"][name] = {
            "byte_path": str(bp),
            "tok_path": str(tp),
            "bytes": nb,
            "tokens": nt,
            "bytes_per_token": round(bpt, 4),
        }
        print(f"  {name:14s} | {nb/1e6:7.2f} MB | {nt/1e6:6.2f}M toks | {bpt:.4f} bytes/tok")

    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Saved Milestone 6B flagship metadata to {meta_path}")


if __name__ == "__main__":
    main()
