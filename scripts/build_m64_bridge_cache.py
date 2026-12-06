"""
Milestone 64 Phase 1 — Fast Zero-Skip BReC-Bridge Teacher Cache Builder:
Streams strictly unseen late shards of FineWeb-Edu (013_00000.parquet) + CodeParrot-Clean,
aligns exact UTF-8 byte boundaries between Qwen3-4B (151k BPE) and MorphChar-16k, and caches:
  - s_ids:        (N, 704) uint16
  - sync_mask:    (N, 703) uint8
  - kd_ids:       (N, 703, 24) uint16   (Top-24 exact prefix-marginalized MorphChar IDs)
  - kd_probs:     (N, 703, 24) float16  (Normalized soft teacher probs at tau=1.5)
  - kd_ent:       (N, 703) float16      (Teacher target entropy for exact KL>=0)
  - rep_s_idx:    (N, 32) int16         (32 evenly spaced sync positions for Span-RepKD)
  - rep_h_t_norm: (N, 32, 2560) float16 (Unit-normalized Qwen3-4B final hidden states)
  - rep_valid:    (N, 32) uint8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import List, Set, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
from huggingface_hub import HfApi
import mlx.core as mx
from mlx_lm import load as load_mlx_lm
import numpy as np
from tokenizers import Tokenizer

from brec.brec_bridge import (
    aggregate_teacher_topk_to_student,
    align_text_window,
    build_exact_prefix_map,
    build_token_byte_lens,
)

SEQ_LEN = 704
K_TEACHER = 48
K_STUDENT = 24
N_REP = 32
TAU = 1.5
BATCH_SIZE = 4
TEACHER_ID = "mlx-community/Qwen3-4B-4bit"


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _val_fingerprints() -> Set[bytes]:
    fps: Set[bytes] = set()
    for p in (Path("data/mix_250mb/val_edu.bin"), Path("data/mix_250mb/val_code.bin")):
        if not p.exists():
            continue
        for doc in p.read_bytes().split(b"\n\n"):
            d = doc.strip()
            if len(d) >= 64:
                fps.add(d[:128])
    return fps


def _pick_last_codeparrot_file() -> str:
    files = HfApi().list_repo_files("codeparrot/codeparrot-clean", repo_type="dataset")
    data_files = sorted(f for f in files if f.endswith(".json.gz") or f.endswith(".parquet"))
    assert data_files, "No data files found in codeparrot/codeparrot-clean"
    return data_files[-1]


def _collect_disjoint_windows(
    ds,
    label: str,
    text_field: str,
    target_windows: int,
    val_fps: Set[bytes],
    q_tok,
    s_tok: Tokenizer,
    s_blens: np.ndarray,
    t_blens: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    print(f"[{_ts()}] Streaming {label} -> {target_windows} aligned windows...")
    windows: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    buf = ""
    t0 = time.perf_counter()
    for row in ds:
        txt = (row.get(text_field) or "").strip()
        if len(txt) < 256:
            continue
        raw_b = txt.encode("utf-8", errors="ignore")
        if raw_b[:128] in val_fps:
            continue
        buf += txt + "\n\n"
        while len(buf) >= 3400 and len(windows) < target_windows:
            chunk = buf[:4096]
            s_ids, t_ids, sync_s, sync_t = align_text_window(chunk, q_tok, s_tok, s_blens, t_blens, seq_len=SEQ_LEN)
            if len(s_ids) == SEQ_LEN and len(sync_s) >= 200 and len(t_ids) <= 1024:
                windows.append((s_ids, t_ids, sync_s, sync_t))
                used_chars = len(s_tok.decode(s_ids.tolist()))
                buf = buf[used_chars:]
                if len(windows) % 300 == 0:
                    print(f"  [{_ts()}] {label}: {len(windows)}/{target_windows} aligned ({time.perf_counter()-t0:.1f}s)")
            else:
                buf = buf[2048:]
        if len(windows) >= target_windows:
            break
    print(f"  [{_ts()}] Collected {len(windows)} disjoint windows from {label} in {time.perf_counter()-t0:.1f}s")
    return windows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/m64_bridge_cache")
    p.add_argument("--n-windows", type=int, default=1800)
    p.add_argument("--edu-frac", type=float, default=0.65)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "bridge_cache.npz"
    meta_path = out_dir / "meta.json"
    if cache_path.exists() and meta_path.exists() and not args.force:
        print(f"[{_ts()}] Cache already exists at {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB). Use --force to rebuild.")
        return

    s_tok = Tokenizer.from_file("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    print(f"[{_ts()}] Loading frozen 4-bit teacher {TEACHER_ID}...")
    teacher, q_tok = load_mlx_lm(TEACHER_ID)
    q_vocab = 151936
    pi, pi_stats = build_exact_prefix_map(q_tok, s_tok, q_vocab)
    s_blens = build_token_byte_lens(s_tok, s_tok.get_vocab_size())
    t_blens = build_token_byte_lens(q_tok, q_vocab)
    print(f"[{_ts()}] PrefixMap ready: {pi_stats}")

    val_fps = _val_fingerprints()
    n_edu = int(round(args.n_windows * args.edu_frac))
    n_code = args.n_windows - n_edu

    edu_shard = "sample/10BT/013_00000.parquet"
    edu_ds = load_dataset("HuggingFaceFW/fineweb-edu", data_files=edu_shard, split="train", streaming=True)
    edu_wins = _collect_disjoint_windows(edu_ds, f"FineWeb-Edu ({edu_shard})", "text", n_edu, val_fps, q_tok, s_tok, s_blens, t_blens)

    code_shard = _pick_last_codeparrot_file()
    code_ds = load_dataset("codeparrot/codeparrot-clean", data_files=code_shard, split="train", streaming=True)
    code_wins = _collect_disjoint_windows(code_ds, f"CodeParrot ({code_shard})", "content", n_code, val_fps, q_tok, s_tok, s_blens, t_blens)

    rng = np.random.default_rng(64001)
    all_wins = [(w, 0) for w in edu_wins] + [(w, 1) for w in code_wins]
    order = rng.permutation(len(all_wins))
    all_wins = [all_wins[i] for i in order]
    N = len(all_wins)
    print(f"[{_ts()}] Extracting Qwen3-4B-4bit PrefixBridge-KL (K={K_STUDENT}) + Span-RepKD over {N} windows (B={BATCH_SIZE})...")

    d_t = 2560
    s_ids_arr = np.zeros((N, SEQ_LEN), dtype=np.uint16)
    sync_mask_arr = np.zeros((N, SEQ_LEN - 1), dtype=np.uint8)
    kd_ids_arr = np.zeros((N, SEQ_LEN - 1, K_STUDENT), dtype=np.uint16)
    kd_probs_arr = np.zeros((N, SEQ_LEN - 1, K_STUDENT), dtype=np.float16)
    kd_ent_arr = np.zeros((N, SEQ_LEN - 1), dtype=np.float16)
    rep_s_idx_arr = np.zeros((N, N_REP), dtype=np.int16)
    rep_ht_arr = np.zeros((N, N_REP, d_t), dtype=np.float16)
    rep_valid_arr = np.zeros((N, N_REP), dtype=np.uint8)
    domain_arr = np.zeros((N,), dtype=np.uint8)

    has_as_linear = hasattr(teacher.model.embed_tokens, "as_linear")
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    tot_sync, tot_t_toks, tot_top1, tot_top24 = 0, 0, 0, 0

    for start in range(0, N, BATCH_SIZE):
        batch = all_wins[start : min(N, start + BATCH_SIZE)]
        bs = len(batch)
        max_len = max(len(w[1]) for w, _ in batch)
        x_np = np.zeros((bs, max_len), dtype=np.int32)
        for b, ((_, t_ids, _, _), _) in enumerate(batch):
            x_np[b, : len(t_ids)] = t_ids
            tot_t_toks += len(t_ids)

        h_b = teacher.model(mx.array(x_np, dtype=mx.int32))  # (bs, max_len, 2560)
        # Slice sync hidden states BEFORE 151k projection to save ~4 GB RAM & ~25% FLOPs
        sync_h_list = []
        sync_lens = []
        rep_h_list = []
        picks_list = []
        for b, ((_, _, sync_s, sync_t), _) in enumerate(batch):
            st_mx = mx.array(sync_t, dtype=mx.int32)
            sync_h_list.append(h_b[b, st_mx, :])
            sync_lens.append(len(sync_t))
            M = len(sync_s)
            picks = np.linspace(0, M - 1, N_REP, dtype=np.int32) if M >= N_REP else np.arange(M, dtype=np.int32)
            picks_list.append(picks)
            rep_t_mx = mx.array(sync_t[picks], dtype=mx.int32)
            hr = h_b[b, rep_t_mx, :].astype(mx.float32)
            rep_h_list.append(hr / mx.maximum(mx.sqrt(mx.sum(hr * hr, axis=-1, keepdims=True)), 1e-6))

        h_cat = mx.concatenate(sync_h_list, axis=0)  # (sum_M, 2560)
        logits_cat = teacher.model.embed_tokens.as_linear(h_cat) if has_as_linear else teacher.lm_head(h_cat)
        top_idx_cat = mx.argpartition(-logits_cat, kth=K_TEACHER, axis=-1)[..., :K_TEACHER]
        top_val_cat = mx.take_along_axis(logits_cat, top_idx_cat, axis=-1).astype(mx.float32)
        mx.eval(top_idx_cat, top_val_cat, *rep_h_list)

        top_idx_np = np.array(top_idx_cat)
        top_val_np = np.array(top_val_cat)

        off = 0
        for b, ((s_ids, _, sync_s, _), dom) in enumerate(batch):
            i = start + b
            M = sync_lens[b]
            s_ids_arr[i] = s_ids
            domain_arr[i] = dom

            st_ids, st_probs, st_ent = aggregate_teacher_topk_to_student(
                top_idx_np[off : off + M], top_val_np[off : off + M], pi, tau=TAU, k_student=K_STUDENT
            )
            off += M
            valid_rows = st_probs.sum(axis=-1) > 0.5
            valid_s = sync_s[valid_rows]
            sync_mask_arr[i, valid_s] = 1
            kd_ids_arr[i, valid_s] = st_ids[valid_rows]
            kd_probs_arr[i, valid_s] = st_probs[valid_rows]
            kd_ent_arr[i, valid_s] = st_ent[valid_rows]

            picks = picks_list[b]
            k_act = len(picks)
            rep_s_idx_arr[i, :k_act] = sync_s[picks].astype(np.int16)
            rep_ht_arr[i, :k_act] = np.array(rep_h_list[b]).astype(np.float16)
            rep_valid_arr[i, :k_act] = 1

            gt_next = s_ids[valid_s + 1]
            v_ids = st_ids[valid_rows]
            tot_sync += len(valid_s)
            tot_top1 += int(np.sum(v_ids[:, 0] == gt_next))
            tot_top24 += int(np.sum(np.any(v_ids == gt_next[:, None], axis=-1)))

        done = min(N, start + BATCH_SIZE)
        if done % 100 == 0 or done == N:
            dt = time.perf_counter() - t0
            rate = tot_t_toks / max(1e-6, dt)
            eta = (N - done) * (dt / done) / 60.0
            print(
                f"  [{_ts()}] {done:4d}/{N} | {rate:6.0f} t_tok/s | sync={100*tot_sync/(done*(SEQ_LEN-1)):.1f}% | "
                f"Top1={100*tot_top1/max(1,tot_sync):.1f}% Top{K_STUDENT}={100*tot_top24/max(1,tot_sync):.1f}% | "
                f"PeakRAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    np.savez(
        cache_path,
        s_ids=s_ids_arr,
        sync_mask=sync_mask_arr,
        kd_ids=kd_ids_arr,
        kd_probs=kd_probs_arr,
        kd_ent=kd_ent_arr,
        rep_s_idx=rep_s_idx_arr,
        rep_h_t_norm=rep_ht_arr,
        rep_valid=rep_valid_arr,
        domain=domain_arr,
    )
    meta = {
        "teacher_id": TEACHER_ID,
        "edu_shard": edu_shard,
        "code_shard": code_shard,
        "n_windows": N,
        "n_edu": len(edu_wins),
        "n_code": len(code_wins),
        "seq_len": SEQ_LEN,
        "tau": TAU,
        "k_teacher": K_TEACHER,
        "k_student": K_STUDENT,
        "n_rep": N_REP,
        "sync_density_pct": round(100.0 * tot_sync / (N * (SEQ_LEN - 1)), 2),
        "teacher_top1_pct": round(100.0 * tot_top1 / max(1, tot_sync), 2),
        "teacher_top24_recall_pct": round(100.0 * tot_top24 / max(1, tot_sync), 2),
        "total_teacher_tokens": int(tot_t_toks),
        "build_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "cache_mb": round(cache_path.stat().st_size / 1e6, 1),
        "peak_ram_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\n[{_ts()}] === M64 BRIDGE CACHE READY ===\n" + json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
