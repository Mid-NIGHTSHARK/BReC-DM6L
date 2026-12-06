"""
Milestone 67 Phase 2 — Active BReC-Bridge 3-Arm Controlled Shootout (~22 min):
  Arm 1 (m67_active_seqkd_ce,     61.02M): Pure CE on Qwen3-4B's 2,880 active lessons + 50/50 replay
  Arm 2 (m67_active_bridge_v3,    61.02M): Same + BReC-Bridge v3 (tau=1.0 Conf-KL + h_g4 Span-RepKD)
  Arm 3 (m67_active_grow_imprint, 91.06M): Engram-Grow + BReC-Bridge v3 + Surgical 3-Zone Wake-Up
                                           (18.0x fresh Engram cols [24:96] / 4.0x old cols / 0.35x core)
Evaluates all arms on eval_v2 + full 7-benchmark public suite and verifies Engram wake-up RMS.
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
from brec.brec_bridge import compute_span_rep_kd
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_model
from brec.engram_grow import build_grown_dm6l_v2_50m, load_function_preserving_engram_grow
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import BASE_CKPT, OUT_ROOT, SEQ_LEN, evaluate_pure_brec
from scripts.run_m65a_scratch_bridge_v3 import compute_conf_cond_kl_tau1, forward_hidden_and_g4
from scripts.run_m65b_50m_engram_imprint import init_ridge_projector_g4

M67_CACHE = Path("data/m67_active_bridge/bridge_cache.npz")
M67_ROOT = Path("runs/m67_active_bridge")
M66A_SUM = Path("runs/m66a_engram_grow/m66a_summary.json")
GROW_D_TOTAL = 192  # 96 per head at g2 + 96 per head at g4
OLD_D = 24
NEW_D = 96
N_ENG_HEADS = 8


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _make_grow_masks(old_scale: float, new_scale: float) -> Tuple[mx.array, mx.array]:
    emb_m = np.full((1, NEW_D), new_scale, dtype=np.float32)
    emb_m[:, :OLD_D] = old_scale
    w_m = np.full((1, N_ENG_HEADS, NEW_D), new_scale, dtype=np.float32)
    w_m[:, :, :OLD_D] = old_scale
    return mx.array(emb_m, dtype=mx.float32), mx.array(w_m.reshape(1, N_ENG_HEADS * NEW_D), dtype=mx.float32)


def apply_selective_grow_step(
    old_tree: Any,
    upd_tree: Any,
    core_scale: float,
    old_eng_scale: float,
    mask_emb: mx.array,
    mask_w: mx.array,
    prefix: str = "",
) -> Tuple[Any, int, int, int]:
    """Surgical 3-zone step scaling: 18x fresh Engram cols, 4x old Engram cols, 0.35x core."""
    if isinstance(upd_tree, dict):
        out = {}
        n_split = n_eng = n_core = 0
        for k in upd_tree:
            p = f"{prefix}.{k}" if prefix else str(k)
            if k in old_tree:
                out[k], ns, ne, nc = apply_selective_grow_step(
                    old_tree[k], upd_tree[k], core_scale, old_eng_scale, mask_emb, mask_w, p
                )
                n_split += ns
                n_eng += ne
                n_core += nc
            else:
                out[k] = upd_tree[k]
        return out, n_split, n_eng, n_core
    if isinstance(upd_tree, list):
        out_l = []
        n_split = n_eng = n_core = 0
        for i, (a, b) in enumerate(zip(old_tree, upd_tree)):
            p = f"{prefix}.{i}" if prefix else str(i)
            v, ns, ne, nc = apply_selective_grow_step(a, b, core_scale, old_eng_scale, mask_emb, mask_w, p)
            out_l.append(v)
            n_split += ns
            n_eng += ne
            n_core += nc
        return out_l, n_split, n_eng, n_core

    is_eng = ("engram_g2" in prefix) or ("engram_g4" in prefix)
    delta = upd_tree - old_tree
    if is_eng and prefix.endswith("engram_emb_table.weight"):
        return old_tree + mask_emb * delta, 1, 0, 0
    if is_eng and (prefix.endswith("w_k.weight") or prefix.endswith("w_v.weight")):
        return old_tree + mask_w * delta, 1, 0, 0
    if is_eng:
        return old_tree + old_eng_scale * delta, 0, 1, 0
    return old_tree + core_scale * delta, 0, 0, 1


def measure_engram_wakeup(ckpt_path: Path) -> Dict[str, Any]:
    w = mx.load(str(ckpt_path))
    stats = {}
    for depth in ("engram_g2", "engram_g4"):
        wv = np.array(w[f"{depth}.w_v.weight"].astype(mx.float32)).reshape(768, N_ENG_HEADS, NEW_D)
        wk = np.array(w[f"{depth}.w_k.weight"].astype(mx.float32)).reshape(768, N_ENG_HEADS, NEW_D)
        emb = np.array(w[f"{depth}.engram_emb_table.weight"].astype(mx.float32))
        old_wv = float(np.sqrt(np.mean(wv[:, :, :OLD_D] ** 2)))
        new_wv = float(np.sqrt(np.mean(wv[:, :, OLD_D:] ** 2)))
        old_wk = float(np.sqrt(np.mean(wk[:, :, :OLD_D] ** 2)))
        new_wk = float(np.sqrt(np.mean(wk[:, :, OLD_D:] ** 2)))
        old_emb = float(np.sqrt(np.mean(emb[:, :OLD_D] ** 2)))
        new_emb = float(np.sqrt(np.mean(emb[:, OLD_D:] ** 2)))
        stats[depth] = {
            "wv_old": round(old_wv, 5),
            "wv_new": round(new_wv, 5),
            "wv_ratio_pct": round(100.0 * new_wv / max(1e-9, old_wv), 1),
            "wk_old": round(old_wk, 5),
            "wk_new": round(new_wk, 5),
            "emb_old": round(old_emb, 5),
            "emb_new": round(new_emb, 5),
        }
    return stats


def run_m67_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    tr_replay: np.ndarray,
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    use_bridge: bool,
    grow: bool,
    epochs: int = 2,
    muon_lr: float = 8.0e-5,
    adamw_lr: float = 4.5e-5,
    kl_weight: float = 0.40,
    rep_weight: float = 0.50,
    core_scale: float = 1.0,
    old_eng_scale: float = 1.0,
    new_eng_scale: float = 1.0,
) -> Dict[str, Any]:
    arm_dir = M67_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {arm} (already finished)")
        return json.loads(sum_path.read_text())

    mx.clear_cache()
    mx.reset_peak_memory()
    if grow:
        model, cfg = build_grown_dm6l_v2_50m(
            vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL
        )
        load_function_preserving_engram_grow(model, BASE_CKPT, seed=6701)
    else:
        model, cfg = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
        model.load_weights(str(BASE_CKPT))

    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    N = cache["s_ids"].shape[0]
    b_br, b_rp = 4, 4  # 50/50 replay -> 300 steps/ep * 2 = 600 steps
    steps_per_ep = N // b_br
    total_steps = steps_per_ep * epochs
    warmup_steps = 50
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, muon_lr, adamw_lr, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    proj = init_ridge_projector_g4(model, cache, n_fit_windows=64) if use_bridge else None
    proj_opt = optim.AdamW(learning_rate=2.0e-4, weight_decay=0.01) if use_bridge else None
    if use_bridge:
        proj_opt.init(proj.trainable_parameters())
        mx.eval(proj_opt.state)

    use_selective = grow and (core_scale != 1.0 or old_eng_scale != 1.0 or new_eng_scale != 1.0)
    mask_emb, mask_w = _make_grow_masks(old_eng_scale, new_eng_scale) if use_selective else (None, None)

    rng_br = np.random.default_rng(6711)
    rng_rp = np.random.default_rng(6712)
    order_all = np.concatenate([rng_br.permutation(N) for _ in range(epochs)])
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
        f"steps={total_steps} ({epochs} ep, 50/50 replay) | bridge={use_bridge} | "
        f"scales=core:{core_scale}x/oldEng:{old_eng_scale}x/newEng:{new_eng_scale}x ==="
    )
    t0 = time.perf_counter()
    ce_h, kl_h, rep_h = [], [], []
    logged = False

    for step in range(total_steps):
        idxs = order_all[step * b_br : (step + 1) * b_br]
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
        if use_selective:
            master, ns, ne, nc = apply_selective_grow_step(master, upd_master, core_scale, old_eng_scale, mask_emb, mask_w)
            if not logged:
                print(
                    f"  [{_ts()}] 3-Zone Routing verified: split_engram_matrices={ns} ({old_eng_scale}x/{new_eng_scale}x) | "
                    f"other_engram={ne} ({old_eng_scale}x) | core={nc} ({core_scale}x)"
                )
                logged = True
        else:
            master = upd_master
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
                f"  [{_ts()}] {arm:24s} step={step+1:3d}/{total_steps} | "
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

    if grow:
        reloaded, _ = build_grown_dm6l_v2_50m(
            vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL
        )
    else:
        reloaded, _ = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    ev = evaluate_pure_brec(reloaded, tok, vc, ve, lens_mx, label=arm)
    ev["train_min"] = train_min
    ev["final_ce_50"] = round(float(np.mean(ce_h[-50:])), 4)
    ev["final_kl_50"] = round(float(np.mean(kl_h[-50:])), 4)
    ev["final_rep_50"] = round(float(np.mean(rep_h[-50:])), 4)
    if grow:
        ev["engram_wakeup"] = measure_engram_wakeup(ckpt_path)
        print(f"  [{_ts()}] ENGRAM WAKE-UP DIAGNOSTIC: {json.dumps(ev['engram_wakeup'])}")
    sum_path.write_text(json.dumps(ev, indent=2))
    del reloaded
    gc.collect()
    mx.clear_cache()
    return ev


def main():
    M67_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(M67_CACHE)
    cache = {k: cache_npz[k] for k in cache_npz.files}
    print(f"[{_ts()}] Loaded M67 Active Bridge Cache: {cache['s_ids'].shape[0]} on-policy windows")

    base_res = json.loads((OUT_ROOT / "base_v018_ref.json").read_text())
    results: Dict[str, Any] = {"base_v018": base_res}
    if M66A_SUM.exists():
        results["m66a_passive_grow_bridge"] = json.loads(M66A_SUM.read_text())["m66a_grow_bridge_v3"]

    results["m67_active_seqkd_ce"] = run_m67_arm(
        "m67_active_seqkd_ce", cache, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=False, grow=False,
    )
    results["m67_active_bridge_v3"] = run_m67_arm(
        "m67_active_bridge_v3", cache, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=True, grow=False,
    )
    results["m67_active_grow_imprint"] = run_m67_arm(
        "m67_active_grow_imprint", cache, tr, vc, ve, tok, vb_np, lens_mx,
        use_bridge=True, grow=True, core_scale=0.35, old_eng_scale=4.0, new_eng_scale=18.0,
    )

    (M67_ROOT / "m67_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm | Params | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA | 5-QA BN Avg |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    order_keys = [
        k for k in (
            "base_v018",
            "m66a_passive_grow_bridge",
            "m67_active_seqkd_ce",
            "m67_active_bridge_v3",
            "m67_active_grow_imprint",
        )
        if k in results
    ]
    for k in order_keys:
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
    wakeup = results["m67_active_grow_imprint"].get("engram_wakeup", {})
    report = (
        "# Milestone 67 — Active `BReC-Bridge` (On-Policy Synthesis + Cross-Tokenizer Bridge + Surgical Engram Wake-Up)\n\n"
        + "\n".join(rows)
        + "\n\n**Engram Wake-Up (`m67_active_grow_imprint`):** `"
        + json.dumps(wakeup)
        + "`\n"
    )
    (M67_ROOT / "M67_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
