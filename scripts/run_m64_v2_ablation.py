"""
Milestone 64-v2 — Calibrated 1-Epoch 4-Arm Ablation (Zero Forgetting, Zero Tail-Crushing):
  1. v2_control_ce:  Pure CE (1 epoch, 450 steps, 50/50 replay, gentle LR=6e-5 / 3.5e-5)
  2. v2_cond_kl:     1.0 CE + 0.35 * tau^2 * Support-Restricted Conditional PrefixBridge-KL
  3. v2_repkd_only:  1.0 CE + 0.50 * Span-RepKD (Ridge-init projector + Relational Gram)
  4. v2_bridge_full: 1.0 CE + Conditional PrefixBridge-KL + Span-RepKD
Reuses data/m64_bridge_cache/bridge_cache.npz and runs/m64_brec_bridge/base_v018_ref.json.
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
from brec.brec_bridge import compute_cond_prefix_bridge_kl, compute_span_rep_kd
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_model
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import (
    BASE_CKPT,
    CACHE_PATH,
    OUT_ROOT,
    SEQ_LEN,
    TAU,
    evaluate_pure_brec,
    init_ridge_projector,
)


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_v2_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    tr_replay: np.ndarray,
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    use_cond_kl: bool,
    use_rep: bool,
    muon_lr: float = 6.0e-5,
    adamw_lr: float = 3.5e-5,
    kl_weight: float = 0.35,
    rep_weight: float = 0.50,
) -> Dict[str, Any]:
    arm_dir = OUT_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {arm} (already finished)")
        return json.loads(sum_path.read_text())

    mx.clear_cache()
    mx.reset_peak_memory()
    model, cfg = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=True)
    model.load_weights(str(BASE_CKPT))
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    N = cache["s_ids"].shape[0]
    b_br, b_rp = 4, 4  # 50/50 replay, effective batch=8, 1 single epoch = 450 steps
    total_steps = N // b_br
    warmup_steps = 45
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, muon_lr, adamw_lr, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    proj = init_ridge_projector(model, cache, n_fit_windows=64) if use_rep else None
    proj_opt = optim.AdamW(learning_rate=2.0e-4, weight_decay=0.01) if use_rep else None
    if use_rep:
        proj_opt.init(proj.trainable_parameters())
        mx.eval(proj_opt.state)

    rng_br = np.random.default_rng(6421)
    rng_rp = np.random.default_rng(6422)
    order = rng_br.permutation(N)
    max_rp_start = len(tr_replay) - SEQ_LEN - 1

    def _bridge_loss_fn(m_params, p_params, x_br, sync_m, kd_ids, kd_probs, kd_ent, rep_idx, rep_ht, rep_val):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_br, use_checkpoint=True)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        ce_mean = mx.mean(nn.losses.cross_entropy(logits, x_br[:, 1:], reduction="none"))
        total = ce_mean

        kl_mean = mx.array(0.0)
        if use_cond_kl:
            kl_mean, _ = compute_cond_prefix_bridge_kl(logits, kd_ids, kd_probs, kd_ent, sync_m, tau=TAU)
            total = total + (kl_weight * TAU * TAU) * kl_mean

        rep_l = mx.array(0.0)
        if use_rep:
            proj.update(p_params)
            rep_l, _, _ = compute_span_rep_kd(h, rep_idx, rep_ht, rep_val, proj)
            total = total + rep_weight * rep_l

        return total, (ce_mean, kl_mean, rep_l)

    def _replay_loss_fn(m_params, x_rp):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_rp, use_checkpoint=True)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(logits, x_rp[:, 1:], reduction="none"))

    vg_br = mx.value_and_grad(_bridge_loss_fn, argnums=(0, 1) if use_rep else 0)
    vg_rp = mx.value_and_grad(_replay_loss_fn, argnums=0)

    print(f"\n[{_ts()}] === START {arm} | steps={total_steps} (1 ep, 50/50 replay, lr={muon_lr}/{adamw_lr}) | cond_kl={use_cond_kl} rep={use_rep} ===")
    t0 = time.perf_counter()
    ce_h, kl_h, rep_h = [], [], []

    for step in range(total_steps):
        idxs = order[step * b_br : (step + 1) * b_br]
        x_br = mx.array(cache["s_ids"][idxs].astype(np.int32), dtype=mx.int32)
        sync_m = mx.array(cache["sync_mask"][idxs], dtype=mx.uint8)
        kd_ids = mx.array(cache["kd_ids"][idxs].astype(np.int32), dtype=mx.int32)
        kd_probs = mx.array(cache["kd_probs"][idxs].astype(np.float32), dtype=mx.float32)
        kd_ent = mx.array(cache["kd_ent"][idxs].astype(np.float32), dtype=mx.float32)
        rep_idx = mx.array(cache["rep_s_idx"][idxs].astype(np.int32), dtype=mx.int32)
        rep_ht = mx.array(cache["rep_h_t_norm"][idxs].astype(np.float32), dtype=mx.float32)
        rep_val = mx.array(cache["rep_valid"][idxs], dtype=mx.uint8)

        rp_starts = rng_rp.integers(0, max_rp_start, size=b_rp)
        x_rp = mx.array(np.stack([tr_replay[s : s + SEQ_LEN] for s in rp_starts], axis=0).astype(np.int32), dtype=mx.int32)

        m_bf16 = model.trainable_parameters()
        p_fp32 = proj.trainable_parameters() if use_rep else None

        if use_rep:
            (l_br, (ce_br, kl_br, rep_l)), (g_br, g_proj) = vg_br(
                m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, kd_ent, rep_idx, rep_ht, rep_val
            )
        else:
            (l_br, (ce_br, kl_br, rep_l)), g_br = vg_br(
                m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, kd_ent, rep_idx, rep_ht, rep_val
            )
            g_proj = None
        mx.eval(l_br, ce_br, kl_br, rep_l, g_br)

        l_rp, g_rp = vg_rp(m_bf16, x_rp)
        mx.eval(l_rp, g_rp)

        g_tot = tree_map(lambda a, b: 0.5 * a.astype(mx.float32) + 0.5 * b.astype(mx.float32), g_br, g_rp)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)
        master = opt.apply_gradients(g_tot, master)
        model.update(to_bf16(master))
        if use_rep:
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
                f"  [{_ts()}] {arm:15s} step={step+1:3d}/{total_steps} | "
                f"ce={np.mean(ce_h[-50:]):.4f} ckl={np.mean(kl_h[-50:]):.4f} rep={np.mean(rep_h[-50:]):.4f} | "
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
    ev["final_ckl_50"] = round(float(np.mean(kl_h[-50:])), 4)
    ev["final_rep_50"] = round(float(np.mean(rep_h[-50:])), 4)
    sum_path.write_text(json.dumps(ev, indent=2))
    del reloaded
    gc.collect()
    mx.clear_cache()
    return ev


def main():
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(CACHE_PATH)
    cache = {k: cache_npz[k] for k in cache_npz.files}
    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())

    specs = [
        ("v2_control_ce", False, False),
        ("v2_cond_kl", True, False),
        ("v2_repkd_only", False, True),
        ("v2_bridge_full", True, True),
    ]
    results = {"base_v018": base_res}
    for name, uk, ur in specs:
        results[name] = run_v2_arm(name, cache, tr, vc, ve, tok, vb_np, lens_mx, use_cond_kl=uk, use_rep=ur)

    (OUT_ROOT / "m64_v2_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 BPB | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in ("base_v018", "v2_control_ce", "v2_cond_kl", "v2_repkd_only", "v2_bridge_full"):
        r = results[k]
        i, pub = r["internal"], r["public"]
        rows.append(
            f"| `{k}` | `{i['code_2k_full']:.4f}` | `{i['code_8k_512kb']:.4f}` | `{i['code_16k_512kb']:.4f}` | "
            f"`{i['edu_2k_full']:.4f}` | `{i['algo_id_1500m']:.1f}%` | `{pub['wikitext103_bpb']:.4f}` | "
            f"`{pub['lambada_em']:.1f}%` | `{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`) | "
            f"`{pub['sciq_acc']:.1f}%` | `{pub['winogrande_acc']:.1f}%` | "
            f"`{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`) | `{pub['piqa_acc']:.1f}%` |"
        )
    report = "# Milestone 64-v2 — Support-Restricted Conditional PrefixBridge-KL + Span-RepKD (1-Epoch Ablation)\n\n" + "\n".join(rows) + "\n"
    (OUT_ROOT / "M64_V2_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
