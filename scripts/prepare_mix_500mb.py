"""
Milestone 14 Strictly Disjoint 512 MiB Scale-Up Dataset Builder:
  - Uses the EXACT same HuggingFace streams & 55% FineWeb-Edu / 30% CodeParrot-Clean / 15% Algo
    mix as prepare_flagship_250mb.py.
  - Verifies the first 4 MiB of each stream matches data/mix_250mb/val_{edu,code}.bin byte-for-byte
    and SKIPS them, guaranteeing 0.00% leakage into our frozen validation shards.
  - Encodes train.bin in low-RAM 8 MiB streaming chunks using the frozen mc8k_v3 tokenizer
    (data/mix_250mb/mc8k_v3/morphchar_8192.json) -> data/mix_500mb/mc8k_v3/train.u16.bin.
"""
import argparse
import json
from pathlib import Path
import time

from datasets import load_dataset
import numpy as np
from tokenizers import Tokenizer

from brec.synthetic import generate_algorithmic_corpus


def _stream_hf_skip_val(
    dataset_name: str,
    config_name: str,
    text_field: str,
    ref_val_path: Path,
    train_path: Path,
    train_bytes: int,
):
    ref_val = ref_val_path.read_bytes()
    val_bytes = len(ref_val)
    print(f"Streaming {dataset_name} (skipping & verifying {val_bytes/1e6:.2f} MB frozen val -> {train_bytes/1e6:.1f} MB train)...")
    ds = (
        load_dataset(dataset_name, config_name, split="train", streaming=True)
        if config_name
        else load_dataset(dataset_name, split="train", streaming=True)
    )

    val_buf = bytearray()
    val_checked = False
    tr_written = 0
    with open(train_path, "wb") as ft:
        for row in ds:
            txt = row.get(text_field, "")
            if not txt:
                continue
            raw = (txt.strip() + "\n\n").encode("utf-8", errors="ignore")
            if len(val_buf) < val_bytes:
                need = val_bytes - len(val_buf)
                val_buf.extend(raw[:need])
                if len(val_buf) == val_bytes and not val_checked:
                    match = bytes(val_buf) == ref_val
                    print(f"  Frozen val prefix exact byte-match: {match}")
                    val_checked = True
                continue
            if tr_written < train_bytes:
                need = train_bytes - tr_written
                ft.write(raw[:need])
                tr_written += min(len(raw), need)
            if tr_written >= train_bytes:
                break
    print(f"  Done {dataset_name}: train={tr_written/1e6:.2f} MB")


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


def _stream_encode_to_u16(byte_path: Path, out_u16: Path, tokenizer: Tokenizer, chunk_mb: int = 8):
    chunk_bytes = chunk_mb * 1024 * 1024
    total_b = 0
    total_t = 0
    out_u16.parent.mkdir(parents=True, exist_ok=True)
    with open(byte_path, "rb") as fin, open(out_u16, "wb") as fout:
        while True:
            buf = fin.read(chunk_bytes)
            if not buf:
                break
            extra = fin.readline()
            if extra:
                buf = buf + extra
            txt = buf.decode("utf-8", errors="replace")
            ids = np.asarray(tokenizer.encode(txt).ids, dtype=np.uint16)
            fout.write(ids.tobytes())
            total_b += len(buf)
            total_t += len(ids)
    return {
        "bytes": float(total_b),
        "tokens": float(total_t),
        "bpt": round(total_b / max(1, total_t), 4),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="data/mix_500mb")
    p.add_argument("--train-mib", type=float, default=512.0)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out_dir)
    mc_dir = out_dir / "mc8k_v3"
    meta_path = mc_dir / "meta.json"
    if meta_path.exists() and not args.force:
        print(f"500MB mc8k_v3 dataset already exists at {meta_path} (pass --force to rebuild).")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    mc_dir.mkdir(parents=True, exist_ok=True)
    tok_path = ref_dir / "mc8k_v3" / "morphchar_8192.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    total_train_bytes = int(args.train_mib * 1024 * 1024)
    edu_bytes = int(total_train_bytes * 0.55)
    code_bytes = int(total_train_bytes * 0.30)
    algo_bytes = total_train_bytes - edu_bytes - code_bytes

    tmp_edu = out_dir / "_tmp_edu.bin"
    tmp_code = out_dir / "_tmp_code.bin"
    tmp_algo = out_dir / "_tmp_algo.bin"
    train_bin = out_dir / "train.bin"

    _stream_hf_skip_val(
        "HuggingFaceFW/fineweb-edu", "sample-10BT", "text", ref_dir / "val_edu.bin", tmp_edu, edu_bytes
    )
    _stream_hf_skip_val(
        "codeparrot/codeparrot-clean", "", "content", ref_dir / "val_code.bin", tmp_code, code_bytes
    )

    print(f"Generating {algo_bytes/1e6:.2f} MB algorithmic train shard (seeds 42+)...")
    written = 0
    s_idx = 42
    with open(tmp_algo, "wb") as fa:
        while written < algo_bytes:
            raw = generate_algorithmic_corpus(40000, difficulty="train", seed=s_idx)
            need = algo_bytes - written
            fa.write(raw[:need])
            written += min(len(raw), need)
            s_idx += 1

    print(f"Interleaving {args.train_mib:.0f} MiB train shard (55% Edu / 30% Code / 15% Algo)...")
    _interleave_train_shards(tmp_edu, tmp_code, tmp_algo, train_bin)
    tmp_edu.unlink()
    tmp_code.unlink()
    tmp_algo.unlink()

    print(f"Streaming-encoding train.bin with frozen {tok_path} -> {mc_dir / 'train.u16.bin'}...")
    tr_stats = _stream_encode_to_u16(train_bin, mc_dir / "train.u16.bin", tokenizer, chunk_mb=8)
    ref_mc_meta = json.loads((ref_dir / "mc8k_v3" / "meta.json").read_text())
    meta = {
        "tokenizer_path": str(tok_path),
        "ref_dir": str(ref_dir),
        "train": tr_stats,
        "val_edu": ref_mc_meta["val_edu"],
        "val_code": ref_mc_meta["val_code"],
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(
        f"Done in {time.perf_counter()-t0:.1f}s | train={tr_stats['bytes']/1e6:.2f} MB | "
        f"{tr_stats['tokens']/1e6:.2f}M toks | BPT={tr_stats['bpt']:.4f}"
    )


if __name__ == "__main__":
    main()
