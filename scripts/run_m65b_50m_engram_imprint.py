"""
Milestone 65B — Porting BReC-Bridge v3 & Testing Core-Protected Engram-Imprinting on 50M-v2 (~13 min):
Reuses data/m64_bridge_cache/bridge_cache.npz + base_v018_ref.json + v2_control_ce/summary.json
for an exact 1:1 450-step (1-epoch, 50/50 replay) comparison:
  1. m65b_v3_full_50m:       All 50M-v2 params trained w/ BReC-Bridge v3 (tau=1.0 conf-KL + h_g4 Span-RepKD)
  2. m65b_v3_engram_imprint: Core-Protected Engram-Imprinting (4.0x step on engram_g2/g4, 0.25x on core)
Saves 100% pure BReC-DM6L-v2-50M checkpoints (RepKDProjector strictly discarded before saving).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_bridge import RepKDProjector, compute_span_rep_kd, fit_ridge_projector_init
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_model
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import BASE_CKPT, CACHE_PATH, OUT_ROOT, SEQ_LEN, evaluate_pure_brec
from scripts.run_m65a_scratch_bridge_v3 import compute_conf_cond_kl_tau1, forward_hidden_and_g4

M65B_ROOT = Path("runs/m65b_engram_imprint")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def init_ridge_projector_g4(model, cache: Dict[str, np.ndarray], n_fit_windows: int = 64) -> RepKDProjector:
    hs_list, ht_list = [], []
    for i in range(0, n_fit_windows, 8):
        x = mx.array(cache["s_ids"][i : i + 8].astype(np.int32), dtype=mx.int32)
        _, _, h_g4 = forward_hidden_and_g4(model, x)
        mx.eval(h_g4)
        h_np = np.array(h_g4.astype(mx.float32))
        idx = cache["rep_s_idx"][i : i + 8]
        val = cache["rep_valid"][i : i + 8]
        ht = cache["rep_h_t_norm"][i : i + 8].astype(np.float32)
        for b in range(h_np.shape[0]):
            m = val[b] > 0
            hs_list.append(h_np[b, idx[b, m], :])
            ht_list.append(ht[b, m, :])
    H_s = np.concatenate(hs_list, axis=0)
    H_t = np.concatenate(ht_list, axis=0)
    w_init = fit_ridge_projector_init(H_s, H_t, ridge_lambda=1e-2)
    proj = RepKDProjector(d_student=H_s.shape[1], d_teacher=H_t.shape[1])
    proj.proj.weight = mx.array(w_init, dtype=mx.float32)
    mx.eval(proj.parameters())
    pred = H_s @ w_init.T
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-6)
    ht_u = H_t / np.maximum(np.linalg.norm(H_t, axis=-1, keepdims=True), 1e-6)
    cos0 = float(np.mean(np.sum(pred * ht_u, axis=-1)))
    print(f"  [{_ts()}] Ridge-initialized h_g4 RepKDProjector on {len(H_s)} spans | Step-0 h_g4 Cosine={cos0:.4f}")
    return proj


def apply_differential_step(
    old_tree: Any,
    upd_tree: Any,
    engram_scale: float,
    core_scale: float,
    prefix: str = "",
) -> Tuple[Any, int, int]:
    """
    Applies exact post-optimizer step scaling (immune to AdamW/NorMuon gradient scale-invariance):
      new_w = old_w + scale * (upd_w - old_w)
    Returns (scaled_tree, n_engram_leaves, n_core_leaves).
    """
    if isinstance(upd_tree, dict):
        out = {}
        ne_tot, nc_tot = 0, 0
        for k in upd_tree:
            p = f"{prefix}.{k}" if prefix else str(k)
            if k in old_tree:
                out[k], ne, nc = apply_differential_step(old_tree[k], upd_tree[k], engram_scale, core_scale, p)
                ne_tot += ne
                nc_tot += nc
            else:
                out[k] = upd_tree[k]
        return out, ne_tot, nc_tot
    if isinstance(old_tree, list):
        out_l = []
        ne_tot, nc_tot = 0, 0
        for i, (a, b) in enumerate(zip(old_tree, upd_tree)):
            p = f"{prefix}.{i}" if prefix else str(i)
            v, ne, nc = apply_differential_step(a, b, engram_scale, core_scale, p)
            out_l.append(v)
            ne_tot += ne
            nc_tot += nc
        return out_l, ne_tot, nc_tot
    is_eng = ("engram_g2" in prefix) or ("engram_g4" in prefix)
    sc = engram_scale if is_eng else core_scale
    if sc == 1.0:
        return upd_tree, (1 if is_eng else 0), (0 if is_eng else 1)
    return old_tree + sc * (upd_tree - old_tree), (1 if is_eng else 0), (0 if is_eng else 1)


def run_m65b_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    tr_replay: np.ndarray,
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    engram_scale: float = 1.0,
    core_scale: float = 1.0,
    muon_lr: float = 6.0e-5,
    adamw_lr: float = 3.5e-5,
    kl_weight: float = 0.50,
    rep_weight: float = 0.50,
) -> Dict[str, Any]:
    arm_dir = M65B_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {arm} (already finished)")
        return json.loads(sum_path.read_text())

    mx.clear_cache()
    mx.reset_peak_memory()
    model, cfg = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    model.load_weights(str(BASE_CKPT))
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    # Step-0 parity check
    x_chk = mx.array(cache["s_ids"][:1].astype(np.int32), dtype=mx.int32)
    h1, _, _ = forward_hidden_and_g4(model, x_chk)
    h2, _ = model.forward_hidden(x_chk, use_checkpoint=False)
    assert float(mx.max(mx.abs(h1 - h2)).item()) < 1e-3, "forward_hidden_and_g4 mismatch on 50M-v2"

    N = cache["s_ids"].shape[0]
    b_br, b_rp = 4, 4  # Exact match to v2_control_ce (450 steps, 50/50 replay)
    total_steps = N // b_br
    warmup_steps = 45
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, muon_lr, adamw_lr, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    proj = init_ridge_projector_g4(model, cache, n_fit_windows=64)
    proj_opt = optim.AdamW(learning_rate=2.0e-4, weight_decay=0.01)
    proj_opt.init(proj.trainable_parameters())
    mx.eval(proj_opt.state)

    rng_br = np.random.default_rng(6421)
    rng_rp = np.random.default_rng(6422)
    order = rng_br.permutation(N)
    max_rp_start = len(tr_replay) - SEQ_LEN - 1

    def _bridge_loss_fn(m_params, p_params, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val):
        model.update(m_params)
        proj.update(p_params)
        h, e_eff, h_g4 = forward_hidden_and_g4(model, x_br)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        ce_mean = mx.mean(nn.losses.cross_entropy(logits, x_br[:, 1:], reduction="none"))
        kl_l = compute_conf_cond_kl_tau1(logits, kd_ids, kd_probs, sync_m)
        rep_l, _, _ = compute_span_rep_kd(h_g4, rep_idx, rep_ht, rep_val, proj)
        total = ce_mean + kl_weight * kl_l + rep_weight * rep_l
        return total, (ce_mean, kl_l, rep_l)

    def _replay_loss_fn(m_params, x_rp):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_rp, use_checkpoint=False)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(logits, x_rp[:, 1:], reduction="none"))

    vg_br = mx.value_and_grad(_bridge_loss_fn, argnums=(0, 1))
    vg_rp = mx.value_and_grad(_replay_loss_fn, argnums=0)

    print(
        f"\n[{_ts()}] === START {arm} | steps={total_steps} (1 ep, 50/50 replay) | "
        f"engram_scale={engram_scale}x core_scale={core_scale}x ==="
    )
    t0 = time.perf_counter()
    ce_h, kl_h, rep_h = [], [], []
    logged_leaves = False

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
        p_fp32 = proj.trainable_parameters()

        (l_br, (ce_br, kl_br, rep_l)), (g_br, g_proj) = vg_br(
            m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val
        )
        mx.eval(l_br, ce_br, kl_br, rep_l, g_br, g_proj)

        l_rp, g_rp = vg_rp(m_bf16, x_rp)
        mx.eval(l_rp, g_rp)

        g_tot = tree_map(lambda a, b: 0.5 * a.astype(mx.float32) + 0.5 * b.astype(mx.float32), g_br, g_rp)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)
        upd_master = opt.apply_gradients(g_tot, master)
        if engram_scale != 1.0 or core_scale != 1.0:
            master, n_eng, n_core = apply_differential_step(master, upd_master, engram_scale, core_scale)
            if not logged_leaves:
                print(f"  [{_ts()}] Differential step routing verified: engram_leaves={n_eng} ({engram_scale}x) | core_leaves={n_core} ({core_scale}x)")
                logged_leaves = True
        else:
            master = upd_master
        model.update(to_bf16(master))

        g_proj, _ = optim.clip_grad_norm(g_proj, 1.0)
        proj.update(proj_opt.apply_gradients(g_proj, p_fp32))
        mx.eval(master, model.state, opt.state, proj.state, proj_opt.state, gnorm)

        ce_h.append(float(ce_br.item()))
        kl_h.append(float(kl_br.item()))
        rep_h.append(float(rep_l.item()))

        if (step + 1) % 150 == 0 or step == 0 or (step + 1) == total_steps:
            dt = time.perf_counter() - t0
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] {arm:22s} step={step+1:3d}/{total_steps} | "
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

    reloaded, _ = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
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
    M65B_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(CACHE_PATH)
    cache = {k: cache_npz[k] for k in cache_npz.files}

    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())
    ctrl_res = json.loads((OUT_ROOT / "v2_control_ce" / "summary.json").read_text())

    results = {
        "base_v018": base_res,
        "v2_control_ce": ctrl_res,
        "m65b_v3_full_50m": run_m65b_arm("m65b_v3_full_50m", cache, tr, vc, ve, tok, vb_np, lens_mx, engram_scale=1.0, core_scale=1.0),
        "m65b_v3_engram_imprint": run_m65b_arm("m65b_v3_engram_imprint", cache, tr, vc, ve, tok, vb_np, lens_mx, engram_scale=4.0, core_scale=0.25),
    }

    (M65B_ROOT / "m65b_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm (50M-v2, 1 Ep = 450 Steps) | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in ("base_v018", "v2_control_ce", "m65b_v3_full_50m", "m65b_v3_engram_imprint"):
        r = results[k]
        i, pub = r["internal"], r["public"]
        qa5 = (pub["arc_easy_bnorm"] + pub["sciq_acc"] + pub["winogrande_acc"] + pub["hellaswag_bnorm"] + pub["piqa_acc"]) / 5.0
        rows.append(
            f"| `{k}` | `{i['code_2k_full']:.4f}` | `{i['code_8k_512kb']:.4f}` | `{i['code_16k_512kb']:.4f}` | "
            f"`{i['edu_2k_full']:.4f}` | `{i['algo_id_1500m']:.1f}%` | `{pub['wikitext103_bpb']:.4f}` | "
            f"`{pub['lambada_em']:.1f}%` | `{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`) | "
            f"`{pub['sciq_acc']:.1f}%` | `{pub['winogrande_acc']:.1f}%` | "
            f"`{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`) | `{pub['piqa_acc']:.1f}%` | **`{qa5:.2f}%`** |"
        )
    report = "# Milestone 65B — BReC-Bridge v3 & Core-Protected Engram-Imprinting on `50M-v2`\n\n" + "\n".join(rows) + "\n"
    (M65B_ROOT / "M65B_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
