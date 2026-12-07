"""
Milestone 69 Phase 2 — 7,200-Window Scaled Joint BReC-Bridge v3 on 91.06M Engram-Grow (~40 min):
Concatenates M64 (1,800 raw) + M67 (1,200 active) + M69 (4,200 clean-prose active + raw) = 7,200
strictly unseen bridged windows (~10.1M tokens w/ 50/50 replay, 1 single epoch = 1,800 steps)
and runs an exact 1:1 shootout on 91.06M Function-Preserving Engram-Grow:
  1. m69_scaled_grow_bridge: BReC-Bridge v3 (core:0.20x / oldEng:3.0x / newEng:16.0x)
  2. m69_scaled_grow_ce:     Identical 1:1 Pure-CE control
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.eval_v2 import bench_compiled_decode_v2
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import CACHE_PATH as M64_CACHE, OUT_ROOT, SEQ_LEN
import scripts.run_m67_active_bridge_shootout as m67_mod
from scripts.run_m68_joint_bridge_and_soup import M68_ROOT

M69_CACHE = Path("data/m69_scaled_bridge/bridge_cache.npz")
M69_ROOT = Path("runs/m69_scaled_bridge")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def main():
    M69_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    c64 = np.load(M64_CACHE)
    c67 = np.load(m67_mod.M67_CACHE)
    c69 = np.load(M69_CACHE)
    joint = {k: np.concatenate([c64[k], c67[k], c69[k]], axis=0) for k in c64.files}
    n_tot = joint["s_ids"].shape[0]
    print(f"[{_ts()}] Loaded M69 Unified Bridge Pool: {n_tot} strictly unseen windows ({n_tot//4} steps @ 1 ep, 50/50 replay)")

    m67_mod.M67_ROOT = M69_ROOT
    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())
    m68_res = json.loads((M68_ROOT / "m68_summary.json").read_text())

    bridge_res = m67_mod.run_m67_arm(
        "m69_scaled_grow_bridge",
        joint, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=True,
        grow=True,
        epochs=1,
        muon_lr=7.0e-5,
        adamw_lr=4.0e-5,
        kl_weight=0.35,
        rep_weight=0.50,
        core_scale=0.20,
        old_eng_scale=3.0,
        new_eng_scale=16.0,
    )
    ce_res = m67_mod.run_m67_arm(
        "m69_scaled_grow_ce",
        joint, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=False,
        grow=True,
        epochs=1,
        muon_lr=7.0e-5,
        adamw_lr=4.0e-5,
        core_scale=0.20,
        old_eng_scale=3.0,
        new_eng_scale=16.0,
    )

    # Cold 8K static decode verification on m69_scaled_grow_bridge
    m_br, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=m67_mod.GROW_D_TOTAL)
    m_br.load_weights(str(M69_ROOT / "m69_scaled_grow_bridge" / "model.safetensors"))
    m_br.set_dtype(mx.bfloat16)
    mx.eval(m_br.parameters())
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    dec = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(m_br, 4096), tok, pr_8k, n_tokens=256, n_loops=1)

    results: Dict[str, Any] = {
        "n_windows": int(n_tot),
        "base_v018": base_res,
        "m68_joint_grow_bridge": m68_res["m68_joint_grow_bridge"],
        "m69_scaled_grow_ce": ce_res,
        "m69_scaled_grow_bridge": bridge_res,
        "m69_decode_8k": {
            "tok_per_sec": round(float(dec["tok_per_sec"]), 1),
            "kv_fp16_kb": round(float(dec["kv_fp16_kb"]), 2),
            "prefill_ms": round(float(dec["prefill_ms"]), 2),
        },
    }
    (M69_ROOT / "m69_summary.json").write_text(json.dumps(results, indent=2))

    hdr = "| Arm | Params | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in ("base_v018", "m68_joint_grow_bridge", "m69_scaled_grow_ce", "m69_scaled_grow_bridge"):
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
        f"# Milestone 69 — Scaled `7,200`-Window Clean-Prose Joint `BReC-Bridge v3` (`91.06M`)\n\n"
        + "\n".join(rows)
        + "\n\n- **Engram Wake-Up (`m69_scaled_grow_bridge`):** `"
        + json.dumps(bridge_res.get("engram_wakeup", {}))
        + "`\n- **Cold 8K Static Decode:** `"
        + json.dumps(results["m69_decode_8k"])
        + "`\n"
    )
    (M69_ROOT / "M69_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
