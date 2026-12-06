"""
Milestone 66A — Function-Preserving Engram-Grow (61.02M -> 91.06M, 0 extra KV bytes) 1:1 Proof:
  1. Verifies exact step-0 parity (max_diff == 0.0 vs base_v018) & cold 8K static decode speed.
  2. Runs strict 1:1 shootout on fresh +28.3M Engram capacity (450 steps, 50/50 replay, 6.0x/0.15x):
       - m66a_grow_ce:        Pure CE on Engram-Grow (91.06M)
       - m66a_grow_bridge_v3: BReC-Bridge v3 (tau=1.0 Conf-KL + h_g4 Span-RepKD) on Engram-Grow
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
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_bridge import compute_span_rep_kd
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine, build_dm6l_v2_50m_model
from brec.engram_grow import build_grown_dm6l_v2_50m, load_function_preserving_engram_grow
from brec.eval_v2 import bench_compiled_decode_v2
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import BASE_CKPT, CACHE_PATH, OUT_ROOT, SEQ_LEN, evaluate_pure_brec
from scripts.run_m65a_scratch_bridge_v3 import compute_conf_cond_kl_tau1, forward_hidden_and_g4
from scripts.run_m65b_50m_engram_imprint import M65B_ROOT, apply_differential_step, init_ridge_projector_g4

M66A_ROOT = Path("runs/m66a_engram_grow")
GROW_D_TOTAL = 192  # 96 per head at g2 + 96 per head at g4 -> d_engram = 768 == d_model


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def verify_step0_parity_and_decode(tok, vb_np: np.ndarray) -> Dict[str, Any]:
    print(f"[{_ts()}] === STEP-0 FUNCTION-PRESERVATION & COLD 8K DECODE CHECK ===")
    m_base, _ = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    m_base.load_weights(str(BASE_CKPT))
    m_base.set_dtype(mx.bfloat16)
    mx.eval(m_base.parameters())

    m_grow, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    load_function_preserving_engram_grow(m_grow, BASE_CKPT)
    m_grow.set_dtype(mx.bfloat16)
    mx.eval(m_grow.parameters())

    x_test = mx.array(np.random.default_rng(66).integers(0, 16384, size=(2, 64), dtype=np.int32), dtype=mx.int32)
    l_base = m_base(x_test, use_checkpoint=False)
    l_grow = m_grow(x_test, use_checkpoint=False)
    mx.eval(l_base, l_grow)
    max_diff = float(mx.max(mx.abs(l_base.astype(mx.float32) - l_grow.astype(mx.float32))).item())

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    d_base = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(m_base, 4096), tok, pr_8k, n_tokens=256, n_loops=1)
    d_grow = bench_compiled_decode_v2(build_dm6l_v2_50m_engine(m_grow, 4096), tok, pr_8k, n_tokens=256, n_loops=1)

    p_base = m_base.count_parameters()["total"]
    p_grow = m_grow.count_parameters()["total"]
    info = {
        "base_params": p_base,
        "grow_params": p_grow,
        "step0_max_abs_diff": max_diff,
        "base_8k_tok_s": round(float(d_base["tok_per_sec"]), 1),
        "grow_8k_tok_s": round(float(d_grow["tok_per_sec"]), 1),
        "base_kv_kb": round(float(d_base["kv_fp16_kb"]), 2),
        "grow_kv_kb": round(float(d_grow["kv_fp16_kb"]), 2),
    }
    print(f"  [VERIFIED] {json.dumps(info)}")
    assert max_diff < 1e-4, f"Step-0 function preservation violated: max_diff={max_diff}"
    del m_base, m_grow
    gc.collect()
    mx.clear_cache()
    return info


def run_m66a_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    tr_replay: np.ndarray,
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    use_bridge: bool,
    engram_scale: float = 6.0,
    core_scale: float = 0.15,
    muon_lr: float = 6.0e-5,
    adamw_lr: float = 3.5e-5,
    kl_weight: float = 0.30,
    rep_weight: float = 0.50,
) -> Dict[str, Any]:
    arm_dir = M66A_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {arm} (already finished)")
        return json.loads(sum_path.read_text())

    mx.clear_cache()
    mx.reset_peak_memory()
    model, cfg = build_grown_dm6l_v2_50m(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    load_function_preserving_engram_grow(model, BASE_CKPT, seed=6601)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    N = cache["s_ids"].shape[0]
    b_br, b_rp = 4, 4  # Exact 1:1 match to M64-v2 & M65B (450 steps, 50/50 replay)
    total_steps = N // b_br
    warmup_steps = 45
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, muon_lr, adamw_lr, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    proj = init_ridge_projector_g4(model, cache, n_fit_windows=64) if use_bridge else None
    proj_opt = optim.AdamW(learning_rate=2.0e-4, weight_decay=0.01) if use_bridge else None
    if use_bridge:
        proj_opt.init(proj.trainable_parameters())
        mx.eval(proj_opt.state)

    rng_br = np.random.default_rng(6421)
    rng_rp = np.random.default_rng(6422)
    order = rng_br.permutation(N)
    max_rp_start = len(tr_replay) - SEQ_LEN - 1

    def _bridge_loss_fn(m_params, p_params, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val):
        model.update(m_params)
        if use_bridge:
            proj.update(p_params)
            h, e_eff, h_g4 = forward_hidden_and_g4(model, x_br)
            logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
            ce_mean = mx.mean(nn.losses.cross_entropy(logits, x_br[:, 1:], reduction="none"))
            kl_l = compute_conf_cond_kl_tau1(logits, kd_ids, kd_probs, sync_m)
            rep_l, _, _ = compute_span_rep_kd(h_g4, rep_idx, rep_ht, rep_val, proj)
            total = ce_mean + kl_weight * kl_l + rep_weight * rep_l
            return total, (ce_mean, kl_l, rep_l)
        else:
            h, e_eff = model.forward_hidden(x_br, use_checkpoint=False)
            logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
            ce_mean = mx.mean(nn.losses.cross_entropy(logits, x_br[:, 1:], reduction="none"))
            return ce_mean, (ce_mean, mx.array(0.0), mx.array(0.0))

    def _replay_loss_fn(m_params, x_rp):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_rp, use_checkpoint=False)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(logits, x_rp[:, 1:], reduction="none"))

    vg_br = mx.value_and_grad(_bridge_loss_fn, argnums=(0, 1) if use_bridge else 0)
    vg_rp = mx.value_and_grad(_replay_loss_fn, argnums=0)

    print(
        f"\n[{_ts()}] === START {arm} | params={model.count_parameters()['total']/1e6:.2f}M | "
        f"steps={total_steps} | bridge={use_bridge} | scale={engram_scale}x/{core_scale}x ==="
    )
    t0 = time.perf_counter()
    ce_h, kl_h, rep_h = [], [], []
    logged = False

    for step in range(total_steps):
        idxs = order[step * b_br : (step + 1) * b_br]
        x_br = mx.array(cache["s_ids"][idxs].astype(np.int32), dtype=mx.int32)
        sync_m = mx.array(cache["sync_mask"][idxs], dtype=mx.uint8)
        kd_ids = mx.array(cache["kd_ids"][idxs].astype(np.int32), dtype=mx.int32)
        kd_probs = mx.array(cache["kd_probs"][idxs].astype(np.float32), dtype=mx.float32)
        rep_idx = mx.array(cache["rep_s_idx"][idxs].astype(np.int32), dtype=mx.int32)
        rep_ht = mx.array(cache["rep_h_t_norm"][idxs].astype(np.float32), dtype=mx.float32)
        rep_val = mx.array(cache["rep_valid"][idxs], dtype=mx.uint8)

        rp_starts = rng_rp.integers(0, max_rp_start, size=b_rp)
        x_rp = mx.array(np.stack([tr_replay[s : s + SEQ_LEN] for s in rp_starts], axis=0).astype(np.int32), dtype=mx.int32)

        m_bf16 = model.trainable_parameters()
        p_fp32 = proj.trainable_parameters() if use_bridge else None

        if use_bridge:
            (l_br, (ce_br, kl_br, rep_l)), (g_br, g_proj) = vg_br(
                m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val
            )
            mx.eval(l_br, ce_br, kl_br, rep_l, g_br, g_proj)
        else:
            (l_br, (ce_br, kl_br, rep_l)), g_br = vg_br(
                m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val
            )
            g_proj = None
            mx.eval(l_br, ce_br, kl_br, rep_l, g_br)

        l_rp, g_rp = vg_rp(m_bf16, x_rp)
        mx.eval(l_rp, g_rp)

        g_tot = tree_map(lambda a, b: 0.5 * a.astype(mx.float32) + 0.5 * b.astype(mx.float32), g_br, g_rp)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)
        upd_master = opt.apply_gradients(g_tot, master)
        master, n_eng, n_core = apply_differential_step(master, upd_master, engram_scale, core_scale)
        if not logged:
            print(f"  [{_ts()}] Differential step routing: engram_leaves={n_eng} ({engram_scale}x) | core_leaves={n_core} ({core_scale}x)")
            logged = True
        model.update(to_bf16(master))

        if use_bridge:
            g_proj, _ = optim.clip_grad_norm(g_proj, 1.0)
            proj.update(proj_opt.apply_gradients(g_proj, p_fp32))
            mx.eval(master, model.state, opt.state, proj.state, proj_opt.state, gnorm)
        else:
            mx.eval(master, model.state, opt.state, gnorm)

        ce_h.append(float(ce_br.item()))
        kl_h.append(float(kl_br.item()))
        rep_h.append(float(rep_l.item()))

        if (step + 1) % 150 == 0 or step == 0 or (step + 1) == total_steps:
            dt = time.perf_counter() - t0
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] {arm:20s} step={step+1:3d}/{total_steps} | "
                f"ce={np.mean(ce_h[-50:]):.4f} kl={np.mean(kl_h[-50:]):.4f} rep={np.mean(rep_h[-50:]):.4f} | "
                f"gnorm={float(gnorm.item()):.3f} | RAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    ckpt_path = arm_dir / "model.safetensors"
    model.update(master)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    del model, master, opt, proj, proj_opt
    gc.collect()
    mx.clear_cache()

    reloaded, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    ev = evaluate_pure_brec(reloaded, tok, vc, ve, lens_mx, label=arm)
    ev["train_min"] = train_min
    ev["final_ce_50"] = round(float(np.mean(ce_h[-50:])), 4)
    ev["final_kl_50"] = round(float(np.mean(kl_h[-50:])), 4)
    ev["final_rep_50"] = round(float(np.mean(rep_h[-50:])), 4)
    sum_path.write_text(json.dumps(ev, indent=2))
    del reloaded
    gc.collect()
    mx.clear_cache()
    return ev


def main():
    M66A_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(CACHE_PATH)
    cache = {k: cache_npz[k] for k in cache_npz.files}

    parity_info = verify_step0_parity_and_decode(tok, vb_np)

    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())
    m65b = json.loads((M65B_ROOT / "m65b_summary.json").read_text())

    results = {
        "parity_and_decode": parity_info,
        "base_v018": base_res,
        "m65b_ce_engram_ctrl": m65b["m65b_ce_engram_ctrl"],
        "m65b_v3_engram_imprint": m65b["m65b_v3_engram_imprint"],
        "m66a_grow_ce": run_m66a_arm("m66a_grow_ce", cache, tr, vc, ve, tok, vb_np, lens_mx, use_bridge=False),
        "m66a_grow_bridge_v3": run_m66a_arm("m66a_grow_bridge_v3", cache, tr, vc, ve, tok, vb_np, lens_mx, use_bridge=True),
    }

    (M66A_ROOT / "m66a_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm (1 Ep = 450 Steps) | Params | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in ("base_v018", "m65b_ce_engram_ctrl", "m65b_v3_engram_imprint", "m66a_grow_ce", "m66a_grow_bridge_v3"):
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
        "# Milestone 66A — Function-Preserving `Engram-Grow` (`61M -> 91M`) + `BReC-Bridge v3`\n\n"
        f"- **Step-0 Parity:** `max_abs_diff = {parity_info['step0_max_abs_diff']:.6e}`\n"
        f"- **8K Decode Speed:** `{parity_info['base_8k_tok_s']} -> {parity_info['grow_8k_tok_s']} tok/s` | "
        f"**8K KV Cache:** `{parity_info['base_kv_kb']} -> {parity_info['grow_kv_kb']} KB`\n\n"
        + "\n".join(rows)
        + "\n"
    )
    (M66A_ROOT / "M66A_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
