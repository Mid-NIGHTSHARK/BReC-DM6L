"""
Milestone 41: Ground-Truth Audit of Saved 251.66 MB Checkpoints Under Calibrated eval_v2 (~6-8 min GPU, Zero Training).
Re-evaluates:
  1. B0-Muon-7M      (6_b0_muon_7m_mc8k_250m)     [FP32 + BF16 compiled static decode]
  2. B0-Muon-mc8k    (2b_b0_muon_mc8k_250m_fixed) [FP32 + BF16 compiled static decode]
  3. BReC-v14-7M     (10_v14_7m_250m)             [v0.14.0-baseline + real LoopCD Algo audit]
  4. BReC-v15-7M     (11_v15_7m_250m)             [M40 rejected candidate]
Writes:
  - runs/m25_overnight/M41_TRUTH_AUDIT.md
  - runs/m25_overnight/m41_audit_summary.json
"""
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

from brec.brec_v14 import BReCV14Model, StaticBReCV14Engine, make_v14_7m_config
from brec.brec_v15 import BReCV15Model, StaticBReCV15Engine, make_v15_7m_config
from brec.eval_v2 import (
    LoopCDWrapperV2,
    StaticDenseB0Engine,
    audit_and_build_clean_algo_id,
    bench_compiled_decode_v2,
    eval_algo_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
    extract_train_algo_lines,
)
from brec.morphchar import extract_vocab_byte_tables
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m27_showdown import make_b0_7m_config


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def main():
    t0 = time.perf_counter()
    data_dir = Path("data/mix_250mb")
    out_root = Path("runs/m25_overnight")

    tok, _, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    vocab_size = tok.get_vocab_size()
    vb16_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    print(f"[{_ts()}] Step 1: Auditing eval_algo_id.json leakage against train.bin & building eval_algo_id_clean.json...")
    leak_report, clean_algo_path = audit_and_build_clean_algo_id(data_dir)
    train_lines = extract_train_algo_lines(data_dir / "train.bin")
    print(f"  Legacy eval_algo_id.json verbatim leak: {leak_report['legacy_leaked_count']}/{leak_report['legacy_total']} ({leak_report['legacy_leaked_pct']}%)")
    print(f"  By task: {leak_report['legacy_leak_by_task']}")

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]

    specs = [
        ("b0_7m", "B0-Muon-7M (6.89M Dense)", out_root / "6_b0_muon_7m_mc8k_250m" / "model.safetensors"),
        ("b0_16m", "B0-Muon-mc8k (15.88M Dense)", out_root / "2b_b0_muon_mc8k_250m_fixed" / "model.safetensors"),
        ("v14_7m", "BReC-v14-7M (7.04M Baseline)", out_root / "10_v14_7m_250m" / "model.safetensors"),
        ("v15_7m", "BReC-v15-7M (7.09M M40)", out_root / "11_v15_7m_250m" / "model.safetensors"),
    ]

    results: Dict[str, Any] = {}
    loopcd_results: Dict[str, Any] = {}

    for key, label, ckpt in specs:
        if not ckpt.exists():
            print(f"[{_ts()}] MISSING checkpoint: {ckpt} — skipping {key}")
            continue

        print(f"\n[{_ts()}] === AUDITING {label} ({ckpt}) ===")
        if key == "b0_7m":
            cfg = make_b0_7m_config(vocab_size=vocab_size, seq_len=max(4096, seq_len * 4))
            model = DenseB0MuonRef(cfg)
            model.load_weights(str(ckpt))
            mx.eval(model.parameters())
            eng = StaticDenseB0Engine(model, global_cap=4096)
            dec_fp32 = bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)
            # Also benchmark BF16 compiled decode for fair hardware comparison vs BF16 BReC
            model_bf = DenseB0MuonRef(cfg)
            model_bf.load_weights(str(ckpt))
            model_bf.set_dtype(mx.bfloat16)
            mx.eval(model_bf.parameters())
            eng_bf = StaticDenseB0Engine(model_bf, global_cap=4096)
            dec_bf16 = bench_compiled_decode_v2(eng_bf, tok, pr_8k, n_tokens=256, n_loops=1)
            del model_bf, eng_bf
            decode_info = {"fp32_static": dec_fp32, "bf16_static": dec_bf16}
            eval_r = 1
        elif key == "b0_16m":
            cfg = DenseB0RefConfig(vocab_size=vocab_size, seq_len=max(4096, seq_len * 4))
            model = DenseB0MuonRef(cfg)
            model.load_weights(str(ckpt))
            mx.eval(model.parameters())
            eng = StaticDenseB0Engine(model, global_cap=4096)
            dec_fp32 = bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=1)
            model_bf = DenseB0MuonRef(cfg)
            model_bf.load_weights(str(ckpt))
            model_bf.set_dtype(mx.bfloat16)
            mx.eval(model_bf.parameters())
            eng_bf = StaticDenseB0Engine(model_bf, global_cap=4096)
            dec_bf16 = bench_compiled_decode_v2(eng_bf, tok, pr_8k, n_tokens=256, n_loops=1)
            del model_bf, eng_bf
            decode_info = {"fp32_static": dec_fp32, "bf16_static": dec_bf16}
            eval_r = 1
        elif key == "v14_7m":
            cfg = make_v14_7m_config(seq_len=seq_len)
            model = BReCV14Model(cfg, vb16_np)
            model.load_weights(str(ckpt))
            model.set_dtype(mx.bfloat16)
            mx.eval(model.parameters())
            eng = StaticBReCV14Engine(model, global_cap=4096)
            decode_info = {
                "r2_bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=2),
                "r3_bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=3),
            }
            eval_r = 3
        else:
            cfg = make_v15_7m_config(seq_len=seq_len)
            model = BReCV15Model(cfg, vb16_np)
            model.load_weights(str(ckpt))
            model.set_dtype(mx.bfloat16)
            mx.eval(model.parameters())
            eng = StaticBReCV15Engine(model, global_cap=4096)
            decode_info = {
                "r2_bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=2),
                "r3_bf16_static": bench_compiled_decode_v2(eng, tok, pr_8k, n_tokens=256, n_loops=3),
            }
            eval_r = 3

        lc = eval_matched_long_context_v2(model, vc, ve, lens_mx, base_seq_len=seq_len, n_8k_seqs=64, n_loops_override=eval_r)
        pk = eval_passkey_v2(model, tok, lens_mx, engine=eng, contexts_bytes=(1024, 4096, 8192), n_trials=48, n_loops=eval_r)
        algo_legacy = eval_algo_v2(model, tok, data_dir / "eval_algo_id.json", train_lines=train_lines, max_samples=200)
        algo_clean = eval_algo_v2(model, tok, clean_algo_path, train_lines=None, max_samples=200)
        algo_ood = eval_algo_v2(model, tok, data_dir / "eval_algo_ood.json", train_lines=None, max_samples=200)

        results[key] = {
            "label": label,
            "long_context": lc,
            "passkey_v2": pk,
            "algo_legacy_split": algo_legacy,
            "algo_id_clean": algo_clean,
            "algo_ood": algo_ood,
            "decode_v2": decode_info,
        }
        ms = lc["matched_slice"]
        print(
            f"  CodeFull={lc['code_2k_full']:.4f} | Matched 512KB Code 2K->4K->8K: "
            f"{ms['2K']['code']:.4f} -> {ms['4K']['code']:.4f} -> {ms['8K']['code']:.4f} (d={lc['code_delta_8k_vs_2k_same_bytes']:+.4f})"
        )
        print(
            f"  EduFull ={lc['edu_2k_full']:.4f} | Matched 512KB Edu  2K->4K->8K: "
            f"{ms['2K']['edu']:.4f} -> {ms['4K']['edu']:.4f} -> {ms['8K']['edu']:.4f} (d={lc['edu_delta_8k_vs_2k_same_bytes']:+.4f})"
        )
        print(
            f"  Passkey48 1K/8K: EM={pk['1K']['greedy_em_pct']:.1f}%/{pk['8K']['greedy_em_pct']:.1f}% | "
            f"DigitAcc={pk['1K']['digit_acc_pct']:.1f}%/{pk['8K']['digit_acc_pct']:.1f}% | "
            f"DigitBPB={pk['1K']['digit_bpb']:.2f}/{pk['8K']['digit_bpb']:.2f}"
        )
        print(
            f"  Algo Legacy={algo_legacy['exact_match']*100:.1f}% (Leaked={algo_legacy['leaked_subset']['em']*100:.1f}%, "
            f"Unseen={algo_legacy['unseen_subset']['em']*100:.1f}%) | CleanZeroLeak={algo_clean['exact_match']*100:.1f}% "
            f"{algo_clean['by_task']} | OOD={algo_ood['exact_match']*100:.1f}%"
        )
        print(f"  Decode v2 (256 tok, greedy): {decode_info}")

        # Real non-bypassing LoopCD audit on BReC-v14-7M
        if key == "v14_7m":
            print(f"\n[{_ts()}] === REAL NON-BYPASSING LoopCD AUDIT ON BReC-v14-7M (Clean Zero-Leak Algo + OOD) ===")
            for cd_label, r_v, mode, om in [
                ("R2_base", 2, "base", 0.0),
                ("R2_hidden_0.25", 2, "hidden", 0.25),
                ("R3_base", 3, "base", 0.0),
                ("R3_hidden_0.25", 3, "hidden", 0.25),
                ("R3_logits_0.50", 3, "logits_adaptive", 0.50),
            ]:
                w = LoopCDWrapperV2(model, n_loops=r_v, mode=mode, omega=om)
                ac = eval_algo_v2(w, tok, clean_algo_path, max_samples=200)
                ao = eval_algo_v2(w, tok, data_dir / "eval_algo_ood.json", max_samples=200)
                loopcd_results[cd_label] = {"clean_id": ac, "ood": ao, "calls": w.call_count}
                print(
                    f"  [{cd_label:15s}] CleanID={ac['exact_match']*100:5.1f}% {ac['by_task']} | "
                    f"OOD={ao['exact_match']*100:5.1f}% {ao['by_task']} | calls={w.call_count}"
                )

        del model, eng
        gc.collect()
        mx.clear_cache()

    # Write Markdown Report & JSON
    lines = [
        "# Milestone 41 — Calibrated `eval_v2` Ground-Truth Audit (Saved 251.66 MB Checkpoints)",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max — Zero Slice Bias, Zero Algo Leak, Compiled Static Decode)*",
        "",
        "## 1. Legacy `eval_algo_id.json` Train-Leakage Audit",
        f"- Unique synthetic algorithmic lines in `train.bin`: **{leak_report['train_unique_algo_lines']:,}**",
        f"- Verbatim leaks in legacy `eval_algo_id.json`: **{leak_report['legacy_leaked_count']}/{leak_report['legacy_total']} ({leak_report['legacy_leaked_pct']}%)**",
        f"- Per-task verbatim leak: `{leak_report['legacy_leak_by_task']}`",
        f"- Verified `eval_algo_id_clean.json` leaks: **{leak_report['clean_leaks_verified']}/200 (0.0%)**",
        "",
        "## 2. Calibrated 251.66 MB Leaderboard (Matched 512 KB Long Context + 48-Trial Passkey + Zero-Leak Algo)",
        "",
        "| Model @ 251.66 MB | Code 2K Full | Code 2K->8K (Same 512 KB) | Edu 2K->8K (Same 512 KB) | Algo ID Clean (0-Leak) | Algo OOD | PK 1K/8K Greedy EM | PK 1K/8K Digit BPB | Compiled BF16 Decode @ 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in results.items():
        lc = r["long_context"]
        ms = lc["matched_slice"]
        pk = r["passkey_v2"]
        ac = r["algo_id_clean"]
        ao = r["algo_ood"]
        dv = r["decode_v2"]
        if "bf16_static" in dv:
            dec_s = f"{dv['bf16_static']['tok_per_sec']:.0f} tok/s ({dv['bf16_static']['decode_bytes_per_sec']:.0f} B/s, {dv['bf16_static']['kv_fp16_kb']:.0f} KB)"
        else:
            dec_s = (
                f"R2:{dv['r2_bf16_static']['tok_per_sec']:.0f} / R3:{dv['r3_bf16_static']['tok_per_sec']:.0f} tok/s "
                f"({dv['r3_bf16_static']['decode_bytes_per_sec']:.0f} B/s, {dv['r3_bf16_static']['kv_fp16_kb']:.0f} KB)"
            )
        lines.append(
            f"| **{r['label']}** | **{lc['code_2k_full']:.4f}** | "
            f"{ms['2K']['code']:.4f} -> **{ms['8K']['code']:.4f}** ({lc['code_delta_8k_vs_2k_same_bytes']:+.4f}) | "
            f"{ms['2K']['edu']:.4f} -> {ms['8K']['edu']:.4f} ({lc['edu_delta_8k_vs_2k_same_bytes']:+.4f}) | "
            f"**{ac['exact_match']*100:.1f}%** | {ao['exact_match']*100:.1f}% | "
            f"{pk['1K']['greedy_em_pct']:.1f}% / {pk['8K']['greedy_em_pct']:.1f}% | "
            f"{pk['1K']['digit_bpb']:.2f} / {pk['8K']['digit_bpb']:.2f} | {dec_s} |"
        )

    if loopcd_results:
        lines += [
            "",
            "## 3. Real Non-Bypassing LoopCD Audit on `BReC-v14-7M` (Zero-Leak Algo ID & OOD)",
            "",
            "| LoopCD Mode | Clean ID EM | mod_chain | add | var_trace | OOD EM | OOD var_trace |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for cd_label, v in loopcd_results.items():
            ac, ao = v["clean_id"], v["ood"]
            bt = ac["by_task"]
            lines.append(
                f"| `{cd_label}` | **{ac['exact_match']*100:.1f}%** | {bt.get('mod_chain',0)*100:.1f}% | "
                f"{bt.get('multi_digit_add',0)*100:.1f}% | {bt.get('var_trace',0)*100:.1f}% | "
                f"{ao['exact_match']*100:.1f}% | {ao['by_task'].get('var_trace',0)*100:.1f}% |"
            )

    md_text = "\n".join(lines) + "\n"
    (out_root / "M41_TRUTH_AUDIT.md").write_text(md_text)
    (out_root / "m41_audit_summary.json").write_text(
        json.dumps({"leak_report": leak_report, "results": results, "loopcd_v14": loopcd_results}, indent=2)
    )
    print("\n" + md_text)
    print(f"[{_ts()}] M41 Truth Audit complete in {(time.perf_counter()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
