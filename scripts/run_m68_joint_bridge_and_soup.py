"""
Milestone 68 (~12 min, zero teacher recompute) — Eliminating the Markdown Shift:
  Part A: Zero-training same-basin Passive+Active weight soups (61M and 91M Engram-Grow).
  Part B: Unified 1-Epoch (750 steps, zero memorization) Joint BReC-Bridge v3 on all 3,000
          disjoint M64 (1,800 raw Edu+Code) + M67 (1,200 on-policy lessons) windows + 50/50 replay
          on 91.06M Engram-Grow (core:0.25x / oldEng:3.0x / newEng:14.0x).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_model
from brec.engram_grow import build_grown_dm6l_v2_50m
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import CACHE_PATH as M64_CACHE, OUT_ROOT, SEQ_LEN, evaluate_pure_brec
from scripts.run_m67_active_bridge_shootout import (
    GROW_D_TOTAL,
    M67_CACHE,
    M67_ROOT,
    measure_engram_wakeup,
    run_m67_arm,
)

M68_ROOT = Path("runs/m68_joint_bridge")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def eval_weight_soup(
    name: str,
    ckpt_a: Path,
    ckpt_b: Path,
    alpha: float,
    grow: bool,
    tok,
    vc: np.ndarray,
    ve: np.ndarray,
    vb_np: np.ndarray,
    lens_mx: mx.array,
) -> Dict[str, Any]:
    out_dir = M68_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {name} (already finished)")
        return json.loads(sum_path.read_text())

    print(f"\n[{_ts()}] === BUILDING BASIN SOUP: {name} ({1-alpha:.2f}*{ckpt_a.parent.name} + {alpha:.2f}*{ckpt_b.parent.name}) ===")
    wa = mx.load(str(ckpt_a))
    wb = mx.load(str(ckpt_b))
    merged = [(k, ((1.0 - alpha) * wa[k].astype(mx.float32) + alpha * wb[k].astype(mx.float32))) for k in wa]

    if grow:
        model, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    else:
        model, _ = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    model.load_weights(merged, strict=True)
    mx.eval(model.parameters())

    ckpt_out = out_dir / "model.safetensors"
    model.save_weights(str(ckpt_out))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    ev = evaluate_pure_brec(model, tok, vc, ve, lens_mx, label=name)
    if grow:
        ev["engram_wakeup"] = measure_engram_wakeup(ckpt_out)
    sum_path.write_text(json.dumps(ev, indent=2))
    del model, wa, wb, merged
    gc.collect()
    mx.clear_cache()
    return ev


def main():
    M68_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())
    m67_res = json.loads((M67_ROOT / "m67_summary.json").read_text())

    results: Dict[str, Any] = {
        "base_v018": base_res,
        "m67_active_bridge_v3": m67_res["m67_active_bridge_v3"],
        "m67_active_grow_imprint": m67_res["m67_active_grow_imprint"],
    }

    # Part A: Same-Basin Passive + Active Weight Soups (~3.5 min total)
    results["m68_soup_61m"] = eval_weight_soup(
        "m68_soup_61m",
        Path("runs/m65b_engram_imprint/m65b_v3_engram_imprint/model.safetensors"),
        Path("runs/m67_active_bridge/m67_active_bridge_v3/model.safetensors"),
        alpha=0.5,
        grow=False,
        tok=tok, vc=vc, ve=ve, vb_np=vb_np, lens_mx=lens_mx,
    )
    results["m68_soup_91m"] = eval_weight_soup(
        "m68_soup_91m",
        Path("runs/m66a_engram_grow/m66a_grow_bridge_v3/model.safetensors"),
        Path("runs/m67_active_bridge/m67_active_grow_imprint/model.safetensors"),
        alpha=0.5,
        grow=True,
        tok=tok, vc=vc, ve=ve, vb_np=vb_np, lens_mx=lens_mx,
    )

    # Part B: Unified 1-Epoch Joint Bridge (3,000 unseen windows = M64 + M67, zero memorization)
    c64 = np.load(M64_CACHE)
    c67 = np.load(M67_CACHE)
    joint_cache = {k: np.concatenate([c64[k], c67[k]], axis=0) for k in c64.files}
    print(f"\n[{_ts()}] Concatenated Joint Bridge Cache: {joint_cache['s_ids'].shape[0]} unseen windows (1,800 raw + 1,200 active)")

    # Redirect M67_ROOT temporarily so run_m67_arm saves cleanly under runs/m68_joint_bridge/
    import scripts.run_m67_active_bridge_shootout as m67_mod
    m67_mod.M67_ROOT = M68_ROOT

    results["m68_joint_grow_bridge"] = run_m67_arm(
        "m68_joint_grow_bridge",
        joint_cache, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=True,
        grow=True,
        epochs=1,
        muon_lr=7.0e-5,
        adamw_lr=4.0e-5,
        kl_weight=0.35,
        rep_weight=0.50,
        core_scale=0.25,
        old_eng_scale=3.0,
        new_eng_scale=14.0,
    )

    (M68_ROOT / "m68_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm | Params | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in (
        "base_v018",
        "m67_active_bridge_v3",
        "m67_active_grow_imprint",
        "m68_soup_61m",
        "m68_soup_91m",
        "m68_joint_grow_bridge",
    ):
        r = results[k]
        i, pub = r["internal"], r["public"]
        qa5 = (pub["arc_easy_bnorm"] + pub["sciq_acc"] + pub["winogrande_acc"] + pub["hellaswag_bnorm"] + pub["piqa_acc"]) / 5.0
        rows.append(
            f"| `{k}` | `{r['params']/1e6:.2f}M` | `{i['code_2k_full']:.4f}` | `{i['code_8k_512kb']:.4f}` | `{i['code_16k_512kb']:.4f}` | "
            f"`{i['edu_2k_full']:.4f}` | `{i['algo_id_1500m']:.1f}%` | `{pub['wikitext103_bpb']:.4f}` | "
            f"`{pub['lambada_em']:.1f}%` | `{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`) | "
            f"`{pub['sciq_acc']:.1f}%` | `{pub['winogrande_acc']:.1f}%` | "
            f"`{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`) | `{pub['piqa_acc']:.1f}%` | **`{qa5:.2f}%`** |"
        )
    report = (
        "# Milestone 68 — Passive+Active Basin Soups & Unified 1-Epoch Joint `BReC-Bridge` (`3,000` Windows)\n\n"
        + "\n".join(rows)
        + "\n\n**Joint Grow Wake-Up:** `"
        + json.dumps(results["m68_joint_grow_bridge"].get("engram_wakeup", {}))
        + "`\n"
    )
    (M68_ROOT / "M68_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
