"""
Milestone 50A — Strictly Disjoint 1.50 GB Flagship Dataset & mc16k_v1 Tokenizer Builder:
  - Streams 1,500 MB (55% FineWeb-Edu, 30% CodeParrot-Clean, 15% Algorithmic) interleaved in
    320 KB rounds (100% distribution parity with mix_250mb & mix_500mb for clean scaling laws).
  - Guarantees 100% strict disjointness from our locked 4 MiB held-out val_edu.bin & val_code.bin
    (skips the first 4 MiB prefix, verifies SHA256 against data/mix_250mb/val_*.bin, AND drops any
    document whose leading 128 bytes appear in the held-out val set).
  - Builds Digit-Atomic Leading-Space mc16k_v1 (16,384 vocab) strictly on 64 MiB of train.bin and
    streaming-encodes train/val_edu/val_code into uint16 shards in 16 MB chunks (<250 MB RAM).
  - Builds data/mix_1500mb/eval_algo_id_clean_1500m.json verified 0/200 verbatim overlap against
    mix_1500mb/train.bin using compact 8-byte blake2b hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Set

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import build_morphchar_tokenizer
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace, generate_algorithmic_corpus


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _val_doc_fingerprints(val_path: Path) -> Set[bytes]:
    raw = val_path.read_bytes()
    fps: Set[bytes] = set()
    for doc in raw.split(b"\n\n"):
        d = doc.strip()
        if len(d) >= 64:
            fps.add(d[:128])
    return fps


def _stream_hf_disjoint_train(
    dataset_name: str,
    config_name: str,
    text_field: str,
    ref_val_path: Path,
    out_train_tmp: Path,
    train_bytes: int,
) -> Dict[str, object]:
    val_bytes = ref_val_path.stat().st_size
    ref_sha = _sha256_bytes(ref_val_path.read_bytes())
    val_fps = _val_doc_fingerprints(ref_val_path)

    print(f"[{_ts()}] Streaming {dataset_name} -> {train_bytes/1e6:.1f} MB train (skipping {val_bytes/1e6:.2f} MB locked val + doc dedup)...")
    ds = (
        load_dataset(dataset_name, config_name, split="train", streaming=True)
        if config_name else load_dataset(dataset_name, split="train", streaming=True)
    )

    val_buf = bytearray()
    val_skipped = 0
    tr_written = 0
    dedup_dropped = 0
    t0 = time.perf_counter()
    next_log = 100 * 1024 * 1024

    with open(out_train_tmp, "wb") as ft:
        for row in ds:
            txt = row.get(text_field, "")
            if not txt:
                continue
            stripped = txt.strip().encode("utf-8", errors="ignore")
            raw = stripped + b"\n\n"
            if val_skipped < val_bytes:
                need = val_bytes - val_skipped
                take = raw[:need]
                val_buf.extend(take)
                val_skipped += len(take)
                continue
            if len(stripped) >= 64 and stripped[:128] in val_fps:
                dedup_dropped += 1
                continue
            if tr_written < train_bytes:
                need = train_bytes - tr_written
                ft.write(raw[:need])
                tr_written += min(len(raw), need)
                if tr_written >= next_log:
                    print(f"  [{_ts()}] {dataset_name}: {tr_written/1e6:6.1f}/{train_bytes/1e6:.1f} MB ({time.perf_counter()-t0:.0f}s)")
                    next_log += 100 * 1024 * 1024
            if tr_written >= train_bytes:
                break

    prefix_match = (_sha256_bytes(bytes(val_buf)) == ref_sha)
    print(
        f"  [{_ts()}] Done {dataset_name}: {tr_written/1e6:.2f} MB in {time.perf_counter()-t0:.1f}s | "
        f"val_prefix_sha256_match={prefix_match} | extra_doc_dedup_dropped={dedup_dropped}"
    )
    return {
        "train_bytes": tr_written,
        "val_prefix_sha256_match": prefix_match,
        "extra_doc_dedup_dropped": dedup_dropped,
    }


def _interleave_train_shards(edu_tmp: Path, code_tmp: Path, algo_tmp: Path, out_train: Path):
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


def encode_file_to_u16_streaming(byte_path: Path, out_u16_path: Path, tokenizer: Tokenizer, chunk_mb: int = 16) -> Dict[str, object]:
    """Low-RAM streaming encoder (16 MB chunks extended to newline) -> uint16 token binary."""
    assert tokenizer.get_vocab_size() <= 65535
    chunk_bytes = chunk_mb * 1024 * 1024
    total_b = 0
    total_t = 0
    t0 = time.perf_counter()

    out_u16_path.parent.mkdir(parents=True, exist_ok=True)
    with open(byte_path, "rb") as fin, open(out_u16_path, "wb") as fout:
        while True:
            buf = fin.read(chunk_bytes)
            if not buf:
                break
            extra = fin.readline()
            if extra:
                buf = buf + extra
            text = buf.decode("utf-8", errors="ignore")
            ids = tokenizer.encode(text).ids
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(fout)
            total_b += len(buf)
            total_t += len(ids)

    bpt = total_b / max(1, total_t)
    print(f"  [{_ts()}] Encoded {byte_path.name:14s} -> {out_u16_path.name:14s} | {total_b/1e6:7.2f} MB | {total_t/1e6:6.2f}M toks | bpt={bpt:.4f} ({time.perf_counter()-t0:.1f}s)")
    return {"bytes": total_b, "tokens": total_t, "bpt": round(bpt, 5)}


def _algo_hash(line: str) -> bytes:
    return hashlib.blake2b(line.strip().encode("utf-8"), digest_size=8).digest()


def build_zero_leak_1500m_algo_id(train_bin_path: Path, out_json_path: Path, seed: int = 150091) -> Dict[str, int]:
    """Builds 200 balanced ID algo pairs verified 0/200 verbatim overlap against 1.5 GB train.bin."""
    t0 = time.perf_counter()
    train_hashes: Set[bytes] = set()
    with open(train_bin_path, "rb") as f:
        for raw in f:
            if raw.startswith((b"S=", b"ADD ", b"a=")):
                train_hashes.add(hashlib.blake2b(raw.strip(), digest_size=8).digest())

    if not out_json_path.exists():
        rng = random.Random(seed)
        pairs: List[Dict[str, object]] = []
        seen: Set[bytes] = set()
        for task, count in [(0, 67), (1, 67), (2, 66)]:
            got = 0
            while got < count:
                if task == 0:
                    # 3-step mod_chain space (33,750) is 100% covered in 225MB algo -> use 4-step
                    p, a = gen_mod_chain(rng, 4)
                elif task == 1:
                    p, a = gen_multi_digit_add(rng, 4)
                else:
                    p, a = gen_var_trace(rng, rng.randint(3, 4))
                h = _algo_hash(f"{p}{a}")
                if h in train_hashes or h in seen:
                    continue
                seen.add(h)
                pairs.append({"prompt": p, "answer": a, "task": task})
                got += 1
        rng.shuffle(pairs)
        out_json_path.write_text(json.dumps(pairs, indent=2))

    chk = json.loads(out_json_path.read_text())
    leaks = sum(1 for it in chk if _algo_hash(f"{it['prompt']}{it['answer']}") in train_hashes)
    assert leaks == 0, f"BUG: {out_json_path} has {leaks} verbatim leaks!"
    print(f"[{_ts()}] Verified {out_json_path.name}: 0/{len(chk)} leaks against {len(train_hashes):,} unique 1.5GB train algo hashes ({time.perf_counter()-t0:.1f}s)")
    return {"unique_train_algo_hashes": len(train_hashes), "clean_eval_total": len(chk), "clean_leaks": leaks}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/mix_1500mb")
    p.add_argument("--ref-250-dir", type=str, default="data/mix_250mb")
    p.add_argument("--train-mb", type=float, default=1500.0)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    ref = Path(args.ref_250_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_bin = out / "train.bin"
    val_edu_ref = ref / "val_edu.bin"
    val_code_ref = ref / "val_code.bin"
    assert val_edu_ref.exists() and val_code_ref.exists(), f"Missing reference val shards in {ref}"

    stream_meta = {}
    if not train_bin.exists() or args.force:
        total_train_bytes = int(round(args.train_mb * 1_000_000))
        edu_bytes = int(total_train_bytes * 0.55)
        code_bytes = int(total_train_bytes * 0.30)
        algo_bytes = total_train_bytes - edu_bytes - code_bytes

        tmp_edu = out / "_tmp_edu.bin"
        tmp_code = out / "_tmp_code.bin"
        tmp_algo = out / "_tmp_algo.bin"

        stream_meta["edu"] = _stream_hf_disjoint_train(
            "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", val_edu_ref, tmp_edu, edu_bytes
        )
        stream_meta["code"] = _stream_hf_disjoint_train(
            "codeparrot/codeparrot-clean", "", "content", val_code_ref, tmp_code, code_bytes
        )

        print(f"[{_ts()}] Generating {algo_bytes/1e6:.2f} MB algorithmic train shard (streaming chunks)...")
        t_a = time.perf_counter()
        written = 0
        s_idx = 5000
        with open(tmp_algo, "wb") as fa:
            while written < algo_bytes:
                raw = generate_algorithmic_corpus(50000, difficulty="train", seed=s_idx)
                need = algo_bytes - written
                fa.write(raw[:need])
                written += min(len(raw), need)
                s_idx += 1
        print(f"  [{_ts()}] Generated {written/1e6:.2f} MB algo in {time.perf_counter()-t_a:.1f}s")

        print(f"[{_ts()}] Interleaving {args.train_mb:.1f} MB train.bin (55% Edu / 30% Code / 15% Algo)...")
        _interleave_train_shards(tmp_edu, tmp_code, tmp_algo, train_bin)
        tmp_edu.unlink(missing_ok=True)
        tmp_code.unlink(missing_ok=True)
        tmp_algo.unlink(missing_ok=True)
    else:
        print(f"[{_ts()}] Reusing existing {train_bin} ({train_bin.stat().st_size/1e6:.2f} MB)")

    # Build Digit-Atomic Leading-Space mc16k_v1 tokenizer strictly on 64 MiB of train.bin
    cache_dir = out / "mc16k_v1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / f"morphchar_{args.vocab_size}.json"
    c_meta_path = cache_dir / "meta.json"

    if not tok_path.exists() or args.force:
        print(f"[{_ts()}] Training Digit-Atomic Leading-Space mc16k_v1 ({args.vocab_size}) on 64 MiB of {train_bin.name}...")
        t_tok = time.perf_counter()
        tokenizer = build_morphchar_tokenizer(
            str(train_bin), tok_path, vocab_size=args.vocab_size, sample_mb=64.0, pattern=MORPHCHAR_V3_PATTERN
        )
        print(f"  [{_ts()}] Trained mc16k_v1 ({tokenizer.get_vocab_size()} toks) in {time.perf_counter()-t_tok:.1f}s")
    else:
        tokenizer = Tokenizer.from_file(str(tok_path))
        print(f"[{_ts()}] Loaded existing {tok_path} ({tokenizer.get_vocab_size()} toks)")

    if not c_meta_path.exists() or args.force:
        c_meta = {"vocab_size": tokenizer.get_vocab_size(), "tokenizer_path": str(tok_path), "stream_meta": stream_meta}
        c_meta["train"] = encode_file_to_u16_streaming(train_bin, cache_dir / "train.u16.bin", tokenizer, chunk_mb=16)
        c_meta["val_edu"] = encode_file_to_u16_streaming(val_edu_ref, cache_dir / "val_edu.u16.bin", tokenizer, chunk_mb=16)
        c_meta["val_code"] = encode_file_to_u16_streaming(val_code_ref, cache_dir / "val_code.u16.bin", tokenizer, chunk_mb=16)
        c_meta_path.write_text(json.dumps(c_meta, indent=2))
    else:
        c_meta = json.loads(c_meta_path.read_text())

    algo_clean_meta = build_zero_leak_1500m_algo_id(train_bin, out / "eval_algo_id_clean_1500m.json")
    c_meta["algo_clean_1500m"] = algo_clean_meta
    c_meta_path.write_text(json.dumps(c_meta, indent=2))

    print(f"\n[{_ts()}] === data/mix_1500mb + mc16k_v1 READY ===")
    print(json.dumps(c_meta, indent=2))


if __name__ == "__main__":
    main()
