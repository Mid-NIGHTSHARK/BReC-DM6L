"""
Milestone 51 — Zero-Shot Public Benchmarks + Flagship 50M SFT v4 Interactive Q&A (~26 min GPU):
  Part A (~3 min): Zero-shot public benchmark suite (WikiText-103 BPB, LAMBADA-OpenAI, ARC-Easy,
                   SciQ, WinoGrande, HellaSwag, PIQA) on BReC-DM6L-18M Base & BReC-DM6L-50M Base.
  Part B (~19 min): SFT v4 Interactive Q&A & <=1.65KB Document Q&A post-training on BReC-DM6L-50M
                    (1,500 steps, 40% pretraining replay, gentle LR=3e-4/2e-4, z-loss=1e-4, bounded ca).
  Part C (~4 min): Full evaluation of BReC-DM6L-50M-Instruct (28_brec_dm6l_50m_sftv4):
                   - Zero-shot 1K/4K/8K/16K/32K Hard Mid-Doc Distractor Needle
                   - Zero-shot 1K/4K/8K/16K/32K Natural-Language Document Q&A
                   - Passkey48 (1K/4K/8K), Retention (Code 2K/8K/16K, Edu 2K, 0-Leak 1500M Algo ID)
                   - Public Benchmark Suite post-SFT + Clean Interactive Q&A Demos.
Writes runs/m25_overnight/M51_50M_PUBLIC_AND_INSTRUCT.md and runs/m25_overnight/m51_summary.json.
"""
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_dm6l_18m import build_dm6l_18m_model
from brec.brec_dm6l_50m import build_dm6l_50m_engine, build_dm6l_50m_model
from brec.eval_v2 import _eval_shard_bpb, eval_algo_v2, eval_matched_long_context_v2, eval_passkey_v2
from brec.posttrain_v3 import MixedPosttrainLoader, eval_distractor_needle_v3
from brec.posttrain_v4_qa import (
    STOP_MARKER,
    build_sft_v4_qa_windows,
    eval_doc_qa_long_context,
    format_qa_prompt,
    generate_qa_static,
)
from brec.public_eval import run_public_benchmark_suite
from scripts.run_m47_dm6l_18m_500m import load_500mb_mc8k_data
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_part_a_public_base(dir_500: Path, dir_250: Path, dir_1500: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 1. BReC-DM6L-18M Base (503 MB)
    tok18, _, _, _, bpt18, vb18, lens18 = load_500mb_mc8k_data(dir_500, dir_250)
    sl18 = int(round((2048.0 / bpt18) / 32.0) * 32)
    m18, _ = build_dm6l_18m_model(vb18, seq_len=sl18)
    m18.load_weights("runs/m25_overnight/22_brec_dm6l_18m_500m/model.safetensors")
    m18.set_dtype(mx.bfloat16)
    mx.eval(m18.parameters())
    out["brec_dm6l_18m_base"] = run_public_benchmark_suite(
        m18, tok18, mx.array(lens18, dtype=mx.int32), seq_len=sl18, label="BReC-DM6L-18M Base (503 MB)"
    )
    del m18
    gc.collect()
    mx.clear_cache()

    # 2. BReC-DM6L-50M Base (1,500 MB)
    tok50, _, _, _, bpt50, vb50, lens50 = load_1500mb_mc16k_data(dir_1500)
    sl50 = int(round((2048.0 / bpt50) / 32.0) * 32)
    m50, _ = build_dm6l_50m_model(vb50, seq_len=sl50, vocab_size=tok50.get_vocab_size(), use_checkpoint=False)
    m50.load_weights("runs/m25_overnight/27_brec_dm6l_50m_1500m/model.safetensors")
    m50.set_dtype(mx.bfloat16)
    mx.eval(m50.parameters())
    out["brec_dm6l_50m_base"] = run_public_benchmark_suite(
        m50, tok50, mx.array(lens50, dtype=mx.int32), seq_len=sl50, label="BReC-DM6L-50M Base (1,500 MB)"
    )
    del m50
    gc.collect()
    mx.clear_cache()
    return out


def run_part_b_c_50m_sft_v4(
    dir_1500: Path,
    out_dir: Path,
    total_steps: int = 1500,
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

    print(f"\n[{_ts()}] === PART B: BReC-DM6L-50M SFT v4 (Interactive Q&A + <=1.65KB Doc Q&A + 40% Replay, {total_steps} steps) ===")
    sft_w, rep_w, pool_stats = build_sft_v4_qa_windows(
        tok, tr, seq_len=seq_len, n_sft_windows=12000, seed=51001, use_hf_pools=True
    )
    print(f"  [SFT v4 Data] {pool_stats}")
    loader = MixedPosttrainLoader(sft_w, rep_w, lens_np, replay_frac=0.40, seed=seed)

    base_ckpt = Path("runs/m25_overnight/27_brec_dm6l_50m_1500m/model.safetensors")
    model, cfg = build_dm6l_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    model.load_weights(str(base_ckpt))
    master_params = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(master_params, model.parameters())

    micro_b, grad_accum = 8, 2  # eff_batch = 16 seqs (~32.9 KB/step -> ~49.3 MB in 1,500 steps)
    warmup = 75
    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=3.0e-4, adam_lr=2.0e-4,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.04, adam_wd=0.05,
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
                raise RuntimeError(f"SFT v4 CIRCUIT-BREAKER at step {step}: non-finite bpb={bv}")
            bytes_seen += bm
            bpb_s += bv
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)
        master_params, gn, lr = c_apply(master_params, acc_g)
        mx.eval(master_params, model.state, opt.state, gn, lr)
        gn_v = float(gn.item())
        if not math.isfinite(gn_v):
            raise RuntimeError(f"SFT v4 CIRCUIT-BREAKER at step {step}: non-finite gnorm={gn_v}")

        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
            ca_v = float(model.effective_char_alpha()[0].item())
            print(
                f"  [{_ts()}] 50m_sftv4 step={step:4d}/{total_steps} | {bytes_seen/1e6:4.1f} MB | lr={float(lr.item()):.5f} | "
                f"tr_bpb={bpb_s/grad_accum:.4f} | Code64={c64:.4f} | ca={ca_v:.3f} | gnorm={gn_v:.3f} | {bytes_seen/dt:,.0f} B/s"
            )

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)

    live_c64 = _eval_shard_bpb(model, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    saver, _ = build_dm6l_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_dm6l_50m_model(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())
    reload_c64 = _eval_shard_bpb(reloaded, vc, lens_mx, seq_len, batch_size=8, max_seqs=64)["bpb"]
    parity_diff = abs(live_c64 - reload_c64)
    print(f"\n  [SFT v4 PARITY] live_Code64={live_c64:.4f} vs reloaded_Code64={reload_c64:.4f} (diff={parity_diff:.5f})")
    assert parity_diff < 0.002

    print(f"\n[{_ts()}] === PART C: EVALUATING BReC-DM6L-50M-Instruct (1K -> 32K RETRIEVAL + DOC Q&A + PUBLIC SUITE) ===")
    lc = eval_matched_long_context_v2(reloaded, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=1)
    max_16k_c = min(32, len(vc) // (seq_len * 8))
    lc["16K_code"] = _eval_shard_bpb(reloaded, vc[: max_16k_c * seq_len * 8], lens_mx, seq_len * 8, batch_size=1)["bpb"]

    algo_1500 = eval_algo_v2(reloaded, tok, dir_1500 / "eval_algo_id_clean_1500m.json", max_samples=200)

    eng = build_dm6l_50m_engine(reloaded, global_cap=16384)
    pk = eval_passkey_v2(reloaded, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=1)
    dn_1_8 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024, 4096, 8192), n_trials=24, seed=9901)
    dn_16_32 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(16384, 32768), n_trials=16, seed=9902)
    dn_all = {**dn_1_8, **dn_16_32}
    doc_qa = eval_doc_qa_long_context(eng, tok, contexts_bytes=(1024, 4096, 8192, 16384, 32768), n_trials=16, seed=51999)

    for tag in ("1K", "4K", "8K", "16K", "32K"):
        print(f"  [Zero-Shot {tag:3s}] DistractorNeedle={dn_all[tag]['greedy_em_pct']:5.1f}% | NaturalDocQA={doc_qa[tag]['em_pct']:5.1f}%")

    demos = {}
    for name, q in [
        ("brec_qa", "Why does BReC-DM6L use much less KV cache than a standard Transformer?"),
        ("unseen_python_fib", "Write a Python function `fibonacci(n)` that returns a list of the first n Fibonacci numbers."),
        ("unseen_python_vowels", "Write a Python function `count_vowels(s)` that returns the number of vowels in a string."),
        ("unseen_systems_qa", "Explain the difference between a list and a tuple in Python."),
    ]:
        demos[name] = generate_qa_static(eng, tok, format_qa_prompt(q), max_new_tokens=160, stop_str=STOP_MARKER)

    pub_sft = run_public_benchmark_suite(reloaded, tok, lens_mx, seq_len=seq_len, label="BReC-DM6L-50M-Instruct (SFT v4)")

    res = {
        "job": "brec_dm6l_50m_sftv4",
        "label": "BReC-DM6L-50M-Instruct (SFT v4)",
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

    pub_base = run_part_a_public_base(dir_500, dir_250, dir_1500)
    sft_res = run_part_b_c_50m_sft_v4(dir_1500, out_root / "28_brec_dm6l_50m_sftv4", total_steps=1500)

    all_pub = [
        ("BReC-DM6L-18M Base (`503 MB`, `~0.18B` tok)", pub_base["brec_dm6l_18m_base"]),
        ("BReC-DM6L-50M Base (`1.5 GB`, `~0.51B` tok)", pub_base["brec_dm6l_50m_base"]),
        ("BReC-DM6L-50M-Instruct (`SFT v4`)", sft_res["public_benchmarks"]),
    ]

    lines = [
        "# Milestone 51 — Public Zero-Shot Benchmarks & Flagship `BReC-DM6L-50M-Instruct` (`32 KB` Interactive Q&A)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Trained Strictly <= 2 KB Context)*",
        "",
        "## 1. Standard Zero-Shot Public Benchmarks (External Hugging Face Parquet Suites)",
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

    lc = sft_res["long_context"]
    dn = sft_res["distractor_needle_1k_to_32k"]
    dq = sft_res["doc_qa_1k_to_32k"]
    pk = sft_res["passkey_v2"]
    al = sft_res["algo_id_clean_1500m"]

    lines += [
        "",
        "## 2. `BReC-DM6L-50M-Instruct` — Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval & Document Q&A",
        f"- **Retention:** `Code 2K = {lc['code_2k_full']:.4f}`, `Code 8K = {lc['matched_slice']['8K']['code']:.4f}`, "
        f"`Code 16K = {lc['16K_code']:.4f}`, `Edu 2K = {lc['edu_2k_full']:.4f}`, `0-Leak 1500M Algo ID = {al['exact_match']*100:.1f}%`",
        "",
        "| Context Length | Multiple of `2 KB` Train | Passkey48 Greedy EM | Hard Mid-Doc Distractor Needle EM | Natural-Language Document Q&A EM |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for tag, mult_s in [("1K", "0.5×"), ("4K", "2×"), ("8K", "4×"), ("16K", "8×"), ("32K", "16×")]:
        pk_s = f"**{pk[tag]['greedy_em_pct']:.1f}%**" if tag in pk else "—"
        lines.append(f"| **{tag}** | {mult_s} | {pk_s} | **{dn[tag]['greedy_em_pct']:.1f}%** | **{dq[tag]['em_pct']:.1f}%** |")

    lines += ["", "## 3. Interactive Q&A Qualitative Transcripts (`BReC-DM6L-50M-Instruct`, Stopped Cleanly on `### End`)", ""]
    for k, v in sft_res["demos"].items():
        lines.append(f"### `{k}`")
        lines.append(v)
        lines.append("")
    lines.append("### `32K_doc_qa_sample`")
    lines.append(dq["32K"]["sample"])
    lines.append("")

    md = "\n".join(lines) + "\n"
    (out_root / "M51_50M_PUBLIC_AND_INSTRUCT.md").write_text(md)
    (out_root / "m51_summary.json").write_text(json.dumps({"public_base": pub_base, "sft_v4": sft_res}, indent=2))
    print("\n" + md)
    print(f"[{_ts()}] Milestone 51 complete in {(time.perf_counter()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
