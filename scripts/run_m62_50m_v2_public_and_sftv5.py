"""
Milestone 62 — External Public Zero-Shot Benchmarks + Flagship BReC-DM6L-v2-50M SFT v5 (~25 min GPU):
  Part A (~3 min): Identical external Hugging Face public benchmark suite (WikiText-103 BPB, LAMBADA-1k,
                   ARC-Easy, SciQ, WinoGrande, HellaSwag-1k, PIQA-1k) on BReC-DM6L-v2-18M Base &
                   BReC-DM6L-v2-50M Base — side-by-side against locked v1 results in m51_summary.json.
  Part B (~18 min): SFT v5 (`44_brec_dm6l_v2_50m_sftv5`, 1,200 steps, 50% pretraining replay, gentle
                    LR=2.0e-4/1.2e-4, 60% retrieval-balanced <=1.65KB Doc Q&A + KV Retrieval, 40% Python/Chat)
                    designed to restore strong 16K-32K retrieval while keeping Code/Edu BPB drift minimal.
  Part C (~4 min): Full 1K->32K zero-shot evaluation (Passkey48, Distractor Needle, Natural Doc Q&A),
                   retention (Code 2K/8K/16K, Edu 2K, 0-Leak 1500M Algo ID), Public Suite post-SFT,
                   and genuinely unseen interactive Q&A transcripts.
Writes runs/m25_overnight/M62_50M_V2_PUBLIC_AND_INSTRUCT.md and runs/m25_overnight/m62_summary.json.
"""
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_v2_18m import build_dm6l_v2_18m_model
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine, build_dm6l_v2_50m_model
from brec.eval_v2 import _eval_shard_bpb, eval_algo_v2, eval_matched_long_context_v2, eval_passkey_v2
from brec.posttrain_v3 import MixedPosttrainLoader, eval_distractor_needle_v3, gen_kv_retrieval_example
from brec.posttrain_v4_qa import (
    STOP_MARKER,
    _BUILTIN_SYSTEMS_QA,
    _load_hf_qa_pools,
    eval_doc_qa_long_context,
    format_qa_prompt,
    format_qa_turn,
    gen_train_doc_qa_example,
    generate_qa_static,
)
from brec.public_eval import run_public_benchmark_suite
from scripts.run_m47_dm6l_18m_500m import load_500mb_mc8k_data
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def build_sft_v5_qa_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_sft_windows: int = 12000,
    seed: int = 62001,
    use_hf_pools: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    SFT v5 retrieval-balanced packing (strictly <= 1.65 KB per training example):
      - 30% Disjoint Natural-Language Document Q&A (<= 1.65 KB)
      - 30% Disjoint Short KV Retrieval (<= 1.65 KB)
      - 25% Clean Python Coding Q&A (HF python_code_instructions + curated)
      - 15% General & Systems Q&A (HF alpaca-cleaned + curated)
    Paired with 50% pretraining replay inside MixedPosttrainLoader to protect base BPB & 32 KB focus.
    """
    rng = random.Random(seed)
    py_pool, gen_pool = _load_hf_qa_pools() if use_hf_pools else ([], [])
    sep_ids = list(tokenizer.encode("\n\n").ids)
    packed: List[List[int]] = []
    cur: List[int] = []

    def _push(txt: str):
        nonlocal cur
        ids = list(tokenizer.encode(txt).ids)
        if len(ids) >= seq_len:
            ids = ids[: seq_len - 1]
        if len(cur) + len(ids) + len(sep_ids) > seq_len:
            if cur:
                pad_need = seq_len - len(cur)
                if pad_need > 0:
                    cur.extend(sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))
                packed.append(cur[:seq_len])
            cur = list(ids)
        else:
            if cur:
                cur.extend(sep_ids)
            cur.extend(ids)

    while len(packed) < n_sft_windows:
        u = rng.random()
        if u < 0.30:
            _push(gen_train_doc_qa_example(rng, max_bytes=1650))
        elif u < 0.60:
            _push(gen_kv_retrieval_example(rng, max_bytes=1650))
        elif u < 0.85:
            if py_pool and rng.random() < 0.94:
                q, a = rng.choice(py_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))
        else:
            if gen_pool and rng.random() < 0.90:
                q, a = rng.choice(gen_pool)
                _push(format_qa_turn(q, a))
            else:
                q, a = rng.choice(_BUILTIN_SYSTEMS_QA)
                _push(format_qa_turn(q, a))

    sft_arr = np.asarray(packed[:n_sft_windows], dtype=np.uint16)
    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_sft_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 62)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_arr = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_arr[i] = replay_tokens[off : off + seq_len]

    stats = {"py_pool_size": len(py_pool), "gen_pool_size": len(gen_pool), "sft_windows": len(sft_arr)}
    return sft_arr, rep_arr, stats


def run_part_a_public_v2_base(dir_500: Path, dir_250: Path, dir_1500: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. BReC-DM6L-v2-18M Base (503 MB)
    tok18, _, _, _, bpt18, vb18, lens18 = load_500mb_mc8k_data(dir_500, dir_250)
    sl18 = int(round((2048.0 / bpt18) / 32.0) * 32)
    m18, _ = build_dm6l_v2_18m_model(vb18, seq_len=sl18, use_checkpoint=False)
    m18.load_weights("runs/m25_overnight/40_brec_dm6l_v2_18m_500m/model.safetensors")
    m18.set_dtype(mx.bfloat16)
    mx.eval(m18.parameters())
    out["brec_dm6l_v2_18m_base"] = run_public_benchmark_suite(
        m18, tok18, mx.array(lens18, dtype=mx.int32), seq_len=sl18, label="BReC-DM6L-v2-18M Base (503 MB)"
    )
    del m18
    gc.collect()
    mx.clear_cache()

    # 2. BReC-DM6L-v2-50M Base (1,500 MB)
    tok50, _, _, _, bpt50, vb50, lens50 = load_1500mb_mc16k_data(dir_1500)
    sl50 = int(round((2048.0 / bpt50) / 32.0) * 32)
    m50, _ = build_dm6l_v2_50m_model(vb50, seq_len=sl50, vocab_size=tok50.get_vocab_size(), use_checkpoint=False)
    m50.load_weights("runs/m25_overnight/43_brec_dm6l_v2_50m_1500m/model.safetensors")
    m50.set_dtype(mx.bfloat16)
    mx.eval(m50.parameters())
    out["brec_dm6l_v2_50m_base"] = run_public_benchmark_suite(
        m50, tok50, mx.array(lens50, dtype=mx.int32), seq_len=sl50, label="BReC-DM6L-v2-50M Base (1,500 MB)"
    )
    del m50
    gc.collect()
    mx.clear_cache()
    return out


def run_part_b_c_50m_v2_sft_v5(
    dir_1500: Path,
    out_dir: Path,
    total_steps: int = 1200,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP Part B/C (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, vb_np, lens_np = load_1500mb_mc16k_data(dir_1500)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    print(
        f"\n[{_ts()}] === PART B: BReC-DM6L-v2-50M SFT v5 "
        f"(60% <=1.65KB Retrieval/DocQA + 40% Python/Chat + 50% Pretrain Replay, {total_steps} steps) ==="
    )
    sft_w, rep_w, pool_stats = build_sft_v5_qa_windows(
        tok, tr, seq_len=seq_len, n_sft_windows=12000, seed=62001, use_hf_pools=True
    )
    print(f"  [SFT v5 Data] {pool_stats}")
    loader = MixedPosttrainLoader(sft_w, rep_w, lens_np, replay_frac=0.50, seed=seed)

    base_ckpt = Path("runs/m25_overnight/43_brec_dm6l_v2_50m_1500m/model.safetensors")
    model, cfg = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    model.load_weights(str(base_ckpt))
    master_params = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(master_params, model.parameters())

    micro_b, grad_accum = 8, 2  # ~32.9 KB/step -> ~39.5 MB in 1,200 steps
    warmup = 60
    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=2.0e-4,
        adam_lr=1.2e-4,
        total_steps=total_steps,
        warmup_steps=warmup,
        min_ratio=0.05,
        muon_wd=0.04,
        adam_wd=0.05,
    )
    opt.init(master_params)
    mx.eval(opt.state)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2])

    def micro_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def apply_fn(master_p, raw_g):
        grads = tree_map(lambda g: g * inv_accum, raw_g)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        nm = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(nm))
        return nm, gn, opt_nm.learning_rate

    c_grad = mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    for step in range(total_steps):
        acc_g = None
        bpb_s = 0.0
        for _ in range(grad_accum):
            xb, bm = loader.next_batch(micro_b)
            lm, bpm, gm = c_grad(xb)
            mx.eval(lm, bpm, gm)
            bv = float(bpm.item())
            if not math.isfinite(bv):
                raise RuntimeError(f"SFT v5 CIRCUIT-BREAKER at step {step}: non-finite bpb={bv}")
            bytes_seen += bm
            bpb_s += bv
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)
        master_params, gn, lr = c_apply(master_params, acc_g)
        mx.eval(master_params, model.state, opt.state, gn, lr)
        gn_v = float(gn.item())
        if not math.isfinite(gn_v):
            raise RuntimeError(f"SFT v5 CIRCUIT-BREAKER at step {step}: non-finite gnorm={gn_v}")

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
            ca_v = float(model.effective_char_alpha()[0].item())
            print(
                f"  [{_ts()}] 50m_v2_sftv5 step={step:4d}/{total_steps} | {bytes_seen/1e6:4.1f} MB | lr={float(lr.item()):.5f} | "
                f"tr_bpb={bpb_s/grad_accum:.4f} | Code64={c64:.4f} | ca={ca_v:.3f} | gnorm={gn_v:.3f} | {bytes_seen/dt:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)

    live_c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    saver, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_dm6l_v2_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = _eval_shard_bpb(reloaded, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [SFT v5 PARITY] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002

    print(f"\n[{_ts()}] === PART C: EVALUATING BReC-DM6L-v2-50M-Instruct (1K -> 32K RETRIEVAL + DOC Q&A + PUBLIC SUITE) ===")
    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    max_16k_c = min(32, len(vc) // (seq_len * 8))
    lc["16K_code"] = _eval_shard_bpb(reloaded, vc[: max_16k_c * seq_len * 8], lens_mx, seq_len * 8, batch_size=1)["bpb"]

    algo_1500 = eval_algo_v2(reloaded, tok, dir_1500 / "eval_algo_id_clean_1500m.json", max_samples=200)

    eng = build_dm6l_v2_50m_engine(reloaded, global_cap=13312)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    dn_1_8 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024, 4096, 8192), n_trials=24, seed=9901)
    dn_16_32 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(16384, 32768), n_trials=16, seed=9902)
    dn_all = {**dn_1_8, **dn_16_32}
    doc_qa = eval_doc_qa_long_context(eng, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=16, seed=51999)

    for tag in ("1K", "4K", "8K", "16K", "32K"):
        print(f"  [Zero-Shot {tag:3s}] DistractorNeedle={dn_all[tag]['greedy_em_pct']:5.1f}% | NaturalDocQA={doc_qa[tag]['em_pct']:5.1f}%")

    # 100% genuinely unseen prompts (not in _BUILTIN_SYSTEMS_QA) + 1 identity check
    demos = {}
    for name, q in [
        ("identity_brec_kv", "Why does BReC-DM6L use much less KV cache than a standard Transformer?"),
        ("truly_unseen_python_merge", "Write a Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list."),
        ("truly_unseen_python_freq", "Write a Python function `word_counts(text)` that returns a dictionary mapping each lowercase word to its frequency."),
        ("truly_unseen_systems_cache", "Explain the difference between a process and a thread in an operating system."),
    ]:
        demos[name] = generate_qa_static(eng, tok, format_qa_prompt(q), max_new_tokens=160, stop_str=STOP_MARKER)

    pub_sft = run_public_benchmark_suite(reloaded, tok, lens_mx, seq_len=seq_len, label="BReC-DM6L-v2-50M-Instruct (SFT v5)")

    res = {
        "job": "brec_dm6l_v2_50m_sftv5",
        "label": "BReC-DM6L-v2-50M-Instruct (SFT v5)",
        "sft_steps": total_steps,
        "sft_mb": round(bytes_seen / 1e6, 2),
        "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2),
        "live_vs_reload_diff": round(parity_diff, 6),
        "pool_stats": pool_stats,
        "long_context": lc,
        "algo_id_clean_1500m": algo_1500,
        "passkey_v2": pk,
        "distractor_needle_1k_to_32k": dn_all,
        "doc_qa_1k_to_32k": doc_qa,
        "public_benchmarks": pub_sft,
        "demos": demos,
    }
    sum_path.write_text(json.dumps(res, indent=2))
    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return res


def main():
    t0 = time.perf_counter()
    dir_250 = Path("data/mix_250mb")
    dir_500 = Path("data/mix_500mb")
    dir_1500 = Path("data/mix_1500mb")
    out_root = Path("runs/m25_overnight")

    m51 = json.loads((out_root / "m51_summary.json").read_text())
    pub_v2_base = run_part_a_public_v2_base(dir_500, dir_250, dir_1500)
    sft_v5 = run_part_b_c_50m_v2_sft_v5(dir_1500, out_root / "44_brec_dm6l_v2_50m_sftv5", total_steps=1200)

    all_pub = [
        ("BReC-DM6L-18M Base (`v1`, 503 MB)", m51["public_base"]["brec_dm6l_18m_base"]),
        ("BReC-DM6L-v2-18M Base (`M59`, 503 MB)", pub_v2_base["brec_dm6l_v2_18m_base"]),
        ("BReC-DM6L-50M Base (`v1`, 1.5 GB)", m51["public_base"]["brec_dm6l_50m_base"]),
        ("BReC-DM6L-v2-50M Base (`M61`, 1.5 GB)", pub_v2_base["brec_dm6l_v2_50m_base"]),
        ("BReC-DM6L-50M-Instruct (`v1` SFT v4)", m51["sft_v4"]["public_benchmarks"]),
        ("BReC-DM6L-v2-50M-Instruct (`v2` SFT v5)", sft_v5["public_benchmarks"]),
    ]

    lines = [
        "# Milestone 62 — `BReC-DM6L-v1` vs `v2` External Public Zero-Shot Benchmarks & `SFT v5` (`32 KB` Instruct)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Trained Strictly <= 2 KB Context)*",
        "",
        "## 1. Standard Zero-Shot Public Benchmarks (External Hugging Face Suites — Identical Evaluator)",
        "",
        "| Model | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, r in all_pub:
        piqa_s = "skip" if r["piqa"].get("skipped") else f"{r['piqa']['acc_pct']:.1f}%"
        lines.append(
            f"| **{lbl}** | **{r['wikitext103']['bpb']:.4f}** | **{r['lambada_openai']['exact_match_pct']:.1f}%** | "
            f"{r['arc_easy']['acc_pct']:.1f}% / **{r['arc_easy']['acc_norm_pct']:.1f}%** | **{r['sciq']['acc_pct']:.1f}%** | "
            f"**{r['winogrande']['acc_pct']:.1f}%** | {r['hellaswag']['acc_pct']:.1f}% / **{r['hellaswag']['acc_norm_pct']:.1f}%** | {piqa_s} |"
        )

    lc = sft_v5["long_context"]
    dn = sft_v5["distractor_needle_1k_to_32k"]
    dq = sft_v5["doc_qa_1k_to_32k"]
    pk = sft_v5["passkey_v2"]
    al = sft_v5["algo_id_clean_1500m"]

    v4_dn = m51["sft_v4"]["distractor_needle_1k_to_32k"]
    v4_dq = m51["sft_v4"]["doc_qa_1k_to_32k"]

    lines += [
        "",
        "## 2. `BReC-DM6L-v2-50M-Instruct` (`SFT v5`) — Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval & Document Q&A",
        f"- **Retention (`SFT v5` vs `SFT v4`):** `Code 2K = {lc['code_2k_full']:.4f}` (v4: 0.6725), "
        f"`Code 8K = {lc['matched_slice']['8K']['code']:.4f}` (v4: 0.5363), "
        f"`Code 16K = {lc['16K_code']:.4f}` (v4: 0.5107), "
        f"`Edu 2K = {lc['edu_2k_full']:.4f}` (v4: 1.2387), "
        f"`0-Leak 1500M Algo ID = {al['exact_match']*100:.1f}%` (v4: 99.0%)",
        "",
        "| Context Length | Multiple of `2 KB` Train | Passkey48 Greedy EM | Distractor Needle (`v5` vs `v4`) | Natural Doc Q&A (`v5` vs `v4`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for tag, mult_s in [("1K", "0.5×"), ("4K", "2×"), ("8K", "4×"), ("16K", "8×"), ("32K", "16×")]:
        pk_s = f"**{pk[tag]['greedy_em_pct']:.1f}%**" if tag in pk else "—"
        lines.append(
            f"| **{tag}** | {mult_s} | {pk_s} | "
            f"**{dn[tag]['greedy_em_pct']:.1f}%** (v4: {v4_dn[tag]['greedy_em_pct']:.1f}%) | "
            f"**{dq[tag]['em_pct']:.1f}%** (v4: {v4_dq[tag]['em_pct']:.1f}%) |"
        )

    lines += ["", "## 3. Qualitative Transcripts (`BReC-DM6L-v2-50M-Instruct`, Stopped Cleanly on `### End`)", ""]
    for k, v in sft_v5["demos"].items():
        lines.append(f"### `{k}`")
        lines.append(v)
        lines.append("")
    lines.append("### `32K_doc_qa_sample`")
    lines.append(dq["32K"]["sample"])
    lines.append("")

    md = "\n".join(lines) + "\n"
    (out_root / "M62_50M_V2_PUBLIC_AND_INSTRUCT.md").write_text(md)
    (out_root / "m62_summary.json").write_text(json.dumps({"public_v2_base": pub_v2_base, "sft_v5": sft_v5}, indent=2))
    print("\n" + md)
    print(f"[{_ts()}] Milestone 62 complete in {(time.perf_counter()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
