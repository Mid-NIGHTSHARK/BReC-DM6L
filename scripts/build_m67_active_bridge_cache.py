"""
Milestone 67 Phase 1 — Active BReC-Bridge (On-Policy Synthesis + Cross-Tokenizer Bridge Cache):
  Step A: Seeds mlx-community/Qwen3-4B-4bit (B=16, enable_thinking=False) strictly from unseen
          late shards (FineWeb-Edu 013_00000.parquet after doc 5000 + CodeParrot file-54 after
          doc 2000) across 4 knowledge-dense styles -> writes 2,880 lessons to lessons.jsonl.
  Step B: Packs lessons into 1,200 exact UTF-8 byte-aligned 704-token windows and extracts
          on-policy PrefixBridge-KL (Top-24) + Span-RepKD (32 spans) into bridge_cache.npz.
100% resumable at both Step A (lessons.jsonl) and Step B (bridge_cache.npz).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Set, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset
from huggingface_hub import HfApi
import mlx.core as mx
import mlx_lm
from mlx_lm import load as load_mlx_lm
import numpy as np
from tokenizers import Tokenizer

from brec.brec_bridge import (
    aggregate_teacher_topk_to_student,
    align_text_window,
    build_exact_prefix_map,
    build_token_byte_lens,
)

TEACHER_ID = "mlx-community/Qwen3-4B-4bit"
SEQ_LEN = 704
K_TEACHER = 48
K_STUDENT = 24
N_REP = 32
TAU = 1.5
GEN_BATCH = 16
GEN_MAX_TOKENS = 300
EXTRACT_BATCH = 4

EDU_PROMPTS = [
    (
        "science_textbook",
        "You are an expert science and engineering textbook author. Rewrite the source excerpt into a clear, self-contained educational lesson covering the core mechanism, key definitions, and one concise Question/Answer check. Do not use meta-commentary.",
        "Source excerpt:\n{seed}\n\nWrite a dense, accurate textbook lesson with one Q&A:",
    ),
    (
        "causal_reasoning",
        "You are a clear instructor explaining real-world cause and effect, physical intuition, and practical problem-solving. Transform the source excerpt into a concrete explanation of why things behave the way they do, including a short practical scenario and its logical outcome.",
        "Source excerpt:\n{seed}\n\nWrite a clear cause-and-effect explanation and worked scenario:",
    ),
    (
        "narrative_logic",
        "You are a skilled editor and analytical writer. Distill the source excerpt into a crisp, well-structured passage with clear entity references, explicit logical transitions, and a two-sentence takeaway.",
        "Source excerpt:\n{seed}\n\nWrite a clear, logically structured explanation:",
    ),
]

CODE_PROMPT = (
    "python_walkthrough",
    "You are a senior Python engineer writing a clean programming textbook. Rewrite or explain the core technique in the source code as a self-contained, idiomatic Python example with brief explanation of inputs, edge cases, and time complexity.",
    "Source code excerpt:\n```python\n{seed}\n```\n\nWrite a clean Python explanation and example:",
)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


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


def _collect_seeds(
    ds,
    text_field: str,
    skip_rows: int,
    n_needed: int,
    val_fps: Set[bytes],
    label: str,
) -> List[str]:
    print(f"[{_ts()}] Collecting {n_needed} fresh seeds from {label} (skip={skip_rows})...")
    seeds: List[str] = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= skip_rows:
            continue
        txt = (row.get(text_field) or "").strip()
        if len(txt) < 350:
            continue
        if txt.encode("utf-8", errors="ignore")[:128] in val_fps:
            continue
        seeds.append(txt[:750])
        if len(seeds) >= n_needed:
            break
    print(f"  [{_ts()}] Collected {len(seeds)} seeds from {label}")
    return seeds


def _format_chat(q_tok, sys_msg: str, user_msg: str) -> List[int]:
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        s = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = q_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return q_tok.encode(s)


def _clean_lesson(text: str) -> str:
    t = _THINK_RE.sub("", text).strip()
    return t


def step_a_synthesize_lessons(
    teacher,
    q_tok,
    lessons_path: Path,
    n_lessons: int,
    edu_frac: float = 0.75,
) -> List[Dict[str, str]]:
    existing: List[Dict[str, str]] = []
    if lessons_path.exists():
        for line in lessons_path.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))
        if len(existing) >= n_lessons:
            print(f"[{_ts()}] Reusing {len(existing)} synthesized lessons from {lessons_path}")
            return existing[:n_lessons]
        print(f"[{_ts()}] Resuming lesson synthesis from {len(existing)}/{n_lessons}...")

    val_fps = _val_fingerprints()
    n_edu = int(round(n_lessons * edu_frac))
    n_code = n_lessons - n_edu

    edu_shard = "sample/10BT/013_00000.parquet"
    edu_ds = load_dataset("HuggingFaceFW/fineweb-edu", data_files=edu_shard, split="train", streaming=True)
    edu_seeds = _collect_seeds(edu_ds, "text", skip_rows=5000, n_needed=n_edu, val_fps=val_fps, label=f"FineWeb-Edu ({edu_shard})")

    code_shard = _pick_last_codeparrot_file()
    code_ds = load_dataset("codeparrot/codeparrot-clean", data_files=code_shard, split="train", streaming=True)
    code_seeds = _collect_seeds(code_ds, "content", skip_rows=2000, n_needed=n_code, val_fps=val_fps, label=f"CodeParrot ({code_shard})")

    # Build deterministic style-balanced job list: 35% science, 25% causal, 15% narrative, 25% python
    jobs: List[Tuple[str, str, str]] = []
    style_cycle = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2]  # 7:5:3 == 35:25:15 within 75% edu
    for i, sd in enumerate(edu_seeds):
        st_name, sys_m, usr_t = EDU_PROMPTS[style_cycle[i % len(style_cycle)]]
        jobs.append((st_name, sys_m, usr_t.format(seed=sd)))
    for sd in code_seeds:
        st_name, sys_m, usr_t = CODE_PROMPT
        jobs.append((st_name, sys_m, usr_t.format(seed=sd)))

    rng = np.random.default_rng(67001)
    order = rng.permutation(len(jobs))
    jobs = [jobs[i] for i in order]

    start_idx = len(existing)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    tot_gen_toks = 0

    with open(lessons_path, "a", encoding="utf-8") as fout:
        for off in range(start_idx, len(jobs), GEN_BATCH):
            batch_jobs = jobs[off : min(len(jobs), off + GEN_BATCH)]
            prompts = [_format_chat(q_tok, sys_m, usr_m) for _, sys_m, usr_m in batch_jobs]
            res = mlx_lm.batch_generate(teacher, q_tok, prompts, max_tokens=GEN_MAX_TOKENS, verbose=False)
            texts = res.texts if hasattr(res, "texts") else res
            for (st_name, _, _), txt in zip(batch_jobs, texts):
                clean = _clean_lesson(txt if isinstance(txt, str) else str(txt))
                tot_gen_toks += len(q_tok.encode(clean, add_special_tokens=False))
                rec = {"style": st_name, "text": clean}
                existing.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            done = len(existing)
            if done % 160 < GEN_BATCH or done == len(jobs):
                dt = time.perf_counter() - t0
                rate = tot_gen_toks / max(1e-6, dt)
                rem_items = len(jobs) - done
                done_new = max(1, done - start_idx)
                eta = rem_items * (dt / done_new) / 60.0
                print(
                    f"  [{_ts()}] Synthesized {done:4d}/{len(jobs)} lessons | {rate:6.1f} gen tok/s | "
                    f"PeakRAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
                )

    return existing


def step_b_extract_bridge_cache(
    teacher,
    q_tok,
    s_tok: Tokenizer,
    lessons: List[Dict[str, str]],
    out_dir: Path,
    target_windows: int,
) -> Dict[str, object]:
    cache_path = out_dir / "bridge_cache.npz"
    meta_path = out_dir / "meta.json"
    q_vocab = 151936
    pi, pi_stats = build_exact_prefix_map(q_tok, s_tok, q_vocab)
    s_blens = build_token_byte_lens(s_tok, s_tok.get_vocab_size())
    t_blens = build_token_byte_lens(q_tok, q_vocab)
    print(f"[{_ts()}] Packing {len(lessons)} active lessons into aligned {SEQ_LEN}-tok windows...")

    # Separate Edu vs Code streams cleanly before interleaving so windows don't mash unrelated formats mid-code
    edu_buf = "\n\n".join(r["text"] for r in lessons if r["style"] != "python_walkthrough" and len(r["text"]) > 120)
    code_buf = "\n\n".join(r["text"] for r in lessons if r["style"] == "python_walkthrough" and len(r["text"]) > 120)

    def _pack_stream(buf: str, dom_id: int, limit: int) -> List[Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]]:
        wins = []
        pos = 0
        n_b = len(buf)
        while pos + 3000 < n_b and len(wins) < limit:
            chunk = buf[pos : pos + 4096]
            s_ids, t_ids, sync_s, sync_t = align_text_window(chunk, q_tok, s_tok, s_blens, t_blens, seq_len=SEQ_LEN)
            if len(s_ids) == SEQ_LEN and len(sync_s) >= 250 and len(t_ids) <= 1024:
                wins.append(((s_ids, t_ids, sync_s, sync_t), dom_id))
                pos += max(512, len(s_tok.decode(s_ids.tolist())))
            else:
                pos += 1500
        return wins

    n_edu_tgt = int(round(target_windows * 0.75))
    n_code_tgt = target_windows - n_edu_tgt
    edu_wins = _pack_stream(edu_buf, 0, n_edu_tgt)
    code_wins = _pack_stream(code_buf, 1, n_code_tgt)
    all_wins = edu_wins + code_wins
    rng = np.random.default_rng(67002)
    all_wins = [all_wins[i] for i in rng.permutation(len(all_wins))]
    N = len(all_wins)
    print(f"[{_ts()}] Packed {N} aligned on-policy windows (edu={len(edu_wins)}, code={len(code_wins)}). Extracting BReC-Bridge v3...")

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

    for start in range(0, N, EXTRACT_BATCH):
        batch = all_wins[start : min(N, start + EXTRACT_BATCH)]
        bs = len(batch)
        max_len = max(len(w[1]) for w, _ in batch)
        x_np = np.zeros((bs, max_len), dtype=np.int32)
        for b, ((_, t_ids, _, _), _) in enumerate(batch):
            x_np[b, : len(t_ids)] = t_ids
            tot_t_toks += len(t_ids)

        h_b = teacher.model(mx.array(x_np, dtype=mx.int32))
        sync_h_list, sync_lens, rep_h_list, picks_list = [], [], [], []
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

        h_cat = mx.concatenate(sync_h_list, axis=0)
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

        done = min(N, start + EXTRACT_BATCH)
        if done % 100 == 0 or done == N:
            dt = time.perf_counter() - t0
            rate = tot_t_toks / max(1e-6, dt)
            eta = (N - done) * (dt / done) / 60.0
            print(
                f"  [{_ts()}] Extract {done:4d}/{N} | {rate:6.0f} t_tok/s | sync={100*tot_sync/(done*(SEQ_LEN-1)):.1f}% | "
                f"OnPolicy Top1={100*tot_top1/max(1,tot_sync):.1f}% Top24={100*tot_top24/max(1,tot_sync):.1f}% | "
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
        "prefix_map": pi_stats,
        "n_lessons": len(lessons),
        "n_windows": N,
        "n_edu_windows": len(edu_wins),
        "n_code_windows": len(code_wins),
        "seq_len": SEQ_LEN,
        "sync_density_pct": round(100.0 * tot_sync / max(1, N * (SEQ_LEN - 1)), 2),
        "on_policy_top1_pct": round(100.0 * tot_top1 / max(1, tot_sync), 2),
        "on_policy_top24_recall_pct": round(100.0 * tot_top24 / max(1, tot_sync), 2),
        "total_teacher_tokens": int(tot_t_toks),
        "extract_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "cache_mb": round(cache_path.stat().st_size / 1e6, 1),
        "peak_ram_gb": round(mx.get_peak_memory() / 1e9, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\n[{_ts()}] === M67 ACTIVE BRIDGE CACHE READY ===\n" + json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/m67_active_bridge")
    p.add_argument("--n-lessons", type=int, default=2880)
    p.add_argument("--target-windows", type=int, default=1200)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "bridge_cache.npz").exists() and (out_dir / "meta.json").exists():
        print(f"[{_ts()}] M67 Active Bridge cache already ready at {out_dir}")
        return

    s_tok = Tokenizer.from_file("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    print(f"[{_ts()}] Loading frozen 4-bit teacher {TEACHER_ID}...")
    teacher, q_tok = load_mlx_lm(TEACHER_ID)

    lessons = step_a_synthesize_lessons(teacher, q_tok, out_dir / "lessons.jsonl", n_lessons=args.n_lessons)
    step_b_extract_bridge_cache(teacher, q_tok, s_tok, lessons, out_dir, target_windows=args.target_windows)


if __name__ == "__main__":
    main()
