"""
Milestone 64 Phase 2 — Strict 3-Arm Controlled Proof of BReC-Bridge on BReC-DM6L-v2-50M:
  Arm 0 (control_ce):       Pure next-token Cross-Entropy on identical unseen Edu+Code + replay
  Arm 1 (prefix_bridge_kl): CE + exact native-vocab PrefixBridge-KL at UTF-8 byte boundaries
  Arm 2 (brec_bridge_full): Arm 1 + Span-RepKD (Ridge-init training-only projector + Relational Gram)
Saves 100% pure BReC-DM6L-v2-50M checkpoints (projector discarded) & evaluates every arm on
eval_v2 (Code 2K/8K/16K, Edu 2K, 0-Leak 1500M Algo ID) + Full Public Suite (7 HF benchmarks).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_bridge import (
    RepKDProjector,
    compute_span_rep_kd,
    fit_ridge_projector_init,
)
from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_model
from brec.eval_v2 import eval_algo_v2
from brec.public_eval import (
    eval_arc_easy,
    eval_hellaswag,
    eval_lambada_openai,
    eval_piqa_safe,
    eval_sciq,
    eval_wikitext103_bpb,
    eval_winogrande,
)
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data

BASE_CKPT = Path("runs/m25_overnight/43_brec_dm6l_v2_50m_1500m/model.safetensors")
CACHE_PATH = Path("data/m64_bridge_cache/bridge_cache.npz")
ALGO_CLEAN_1500M = Path("data/mix_1500mb/eval_algo_id_clean_1500m.json")
OUT_ROOT = Path("runs/m64_brec_bridge")
SEQ_LEN = 704
TAU = 1.5


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def eval_shard_bpb_exact(
    model,
    shard: np.ndarray,
    lens_mx: mx.array,
    seq_len: int,
    max_seqs: int = 0,
    batch_size: int = 4,
) -> float:
    n_avail = len(shard) // seq_len
    n_seqs = min(n_avail, max_seqs) if max_seqs > 0 else n_avail
    tot_nll, tot_bytes = 0.0, 0.0
    for i in range(0, n_seqs, batch_size):
        bs = min(batch_size, n_seqs - i)
        chunk = shard[i * seq_len : (i + bs) * seq_len].reshape(bs, seq_len)
        x = mx.array(chunk, dtype=mx.int32)
        logits = model(x, use_checkpoint=False)[:, :-1, :].astype(mx.float32)
        tgt = x[:, 1:]
        ce = nn.losses.cross_entropy(logits, tgt, reduction="sum")
        nbytes = mx.sum(lens_mx[tgt]).astype(mx.float32)
        mx.eval(ce, nbytes)
        tot_nll += float(ce.item())
        tot_bytes += float(nbytes.item())
    return tot_nll / max(1.0, tot_bytes * math.log(2.0))


def evaluate_pure_brec(
    model,
    tok,
    vc: np.ndarray,
    ve: np.ndarray,
    lens_mx: mx.array,
    label: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[{_ts()}] === EVALUATING {label} ===")
    c2k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=SEQ_LEN, max_seqs=0, batch_size=8)
    e2k = eval_shard_bpb_exact(model, ve, lens_mx, seq_len=SEQ_LEN, max_seqs=0, batch_size=8)
    # 512 KB matched slices for 8K (2400 tok -> 64 seqs) & 16K (4800 tok -> 32 seqs)
    c8k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=2400, max_seqs=64, batch_size=2)
    c16k = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=4800, max_seqs=32, batch_size=1)
    algo = eval_algo_v2(model, tok, ALGO_CLEAN_1500M, max_samples=200)

    wt = eval_wikitext103_bpb(model, tok, lens_mx, seq_len=SEQ_LEN, batch_size=8)
    lam = eval_lambada_openai(model, tok, max_items=1000, batch_size=16)
    arc = eval_arc_easy(model, tok, max_items=0)
    sciq = eval_sciq(model, tok, max_items=0)
    wg = eval_winogrande(model, tok, max_items=0)
    hs = eval_hellaswag(model, tok, max_items=1000)
    piqa = eval_piqa_safe(model, tok, max_items=1000)

    res = {
        "label": label,
        "params": model.count_parameters()["total"],
        "eval_min": round((time.perf_counter() - t0) / 60.0, 2),
        "internal": {
            "code_2k_full": round(c2k, 4),
            "edu_2k_full": round(e2k, 4),
            "code_8k_512kb": round(c8k, 4),
            "code_16k_512kb": round(c16k, 4),
            "algo_id_1500m": round(100.0 * float(algo["exact_match"]), 2),
        },
        "public": {
            "wikitext103_bpb": round(float(wt["bpb"]), 4),
            "lambada_em": round(float(lam["exact_match_pct"]), 2),
            "arc_easy_acc": round(float(arc["acc_pct"]), 2),
            "arc_easy_bnorm": round(float(arc["acc_norm_pct"]), 2),
            "sciq_acc": round(float(sciq["acc_pct"]), 2),
            "winogrande_acc": round(float(wg["acc_pct"]), 2),
            "hellaswag_acc": round(float(hs["acc_pct"]), 2),
            "hellaswag_bnorm": round(float(hs["acc_norm_pct"]), 2),
            "piqa_acc": round(float(piqa.get("acc_pct", 0.0)), 2),
        },
    }
    print(f"  [{_ts()}] {label} DONE ({res['eval_min']:.1f}m): Internal={res['internal']} | Public={res['public']}")
    return res


def init_ridge_projector(model, cache: Dict[str, np.ndarray], n_fit_windows: int = 64) -> RepKDProjector:
    hs_list, ht_list = [], []
    for i in range(0, n_fit_windows, 8):
        x = mx.array(cache["s_ids"][i : i + 8].astype(np.int32), dtype=mx.int32)
        h, _ = model.forward_hidden(x, use_checkpoint=False)
        mx.eval(h)
        h_np = np.array(h.astype(mx.float32))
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
    # Diagnostic step-0 cosine similarity
    pred = H_s @ w_init.T
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-6)
    ht_u = H_t / np.maximum(np.linalg.norm(H_t, axis=-1, keepdims=True), 1e-6)
    cos0 = float(np.mean(np.sum(pred * ht_u, axis=-1)))
    print(f"  [{_ts()}] Ridge-initialized RepKDProjector on {len(H_s)} sync spans | Step-0 Cosine={cos0:.4f}")
    return proj


def run_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    tr_replay: np.ndarray,
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    epochs: int = 2,
    muon_lr: float = 2.5e-4,
    adamw_lr: float = 1.5e-4,
    rep_weight: float = 0.35,
) -> Dict[str, Any]:
    arm_dir = OUT_ROOT / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    sum_path = arm_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {arm} (already finished: {sum_path})")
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
    b_br = 4
    b_rp = 2
    steps_per_ep = N // b_br
    total_steps = steps_per_ep * epochs
    warmup_steps = min(60, total_steps // 10)
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, muon_lr, adamw_lr, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    use_kl = arm in ("prefix_bridge_kl", "brec_bridge_full")
    use_rep = arm == "brec_bridge_full"
    proj = init_ridge_projector(model, cache, n_fit_windows=64) if use_rep else None
    proj_opt = optim.AdamW(learning_rate=3.0e-4, weight_decay=0.01) if use_rep else None
    if use_rep:
        proj_opt.init(proj.trainable_parameters())
        mx.eval(proj_opt.state)

    # Identical deterministic batch order & replay stream across all 3 arms!
    rng_br = np.random.default_rng(6401)
    rng_rp = np.random.default_rng(6402)
    max_rp_start = len(tr_replay) - SEQ_LEN - 1
    order_all = np.concatenate([rng_br.permutation(N) for _ in range(epochs)])

    def _bridge_loss_fn(m_params, p_params, x_br, sync_m, kd_ids, kd_probs, kd_ent, rep_idx, rep_ht, rep_val):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_br, use_checkpoint=True)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        tgt = x_br[:, 1:]
        ce_tok = nn.losses.cross_entropy(logits, tgt, reduction="none")  # (B, L-1)
        ce_mean = mx.mean(ce_tok)

        if not use_kl:
            return ce_mean, (ce_mean, mx.array(0.0), mx.array(0.0))

        logits_t = logits / TAU
        log_p = logits_t - mx.logsumexp(logits_t, axis=-1, keepdims=True)
        gathered_lp = mx.take_along_axis(log_p, kd_ids, axis=-1)
        kl_tok = mx.maximum(-mx.sum(kd_probs * gathered_lp, axis=-1) - kd_ent, 0.0)
        m = sync_m.astype(mx.float32)
        kl_mean = mx.sum(kl_tok * m) / mx.maximum(mx.sum(m), 1.0)
        # Non-sync tokens get 1.0 CE; sync tokens get 0.5 CE + 0.5 * tau^2 * KL
        blended = (1.0 - 0.5 * m) * ce_tok + 0.5 * m * (TAU * TAU) * kl_tok
        total = mx.mean(blended)

        rep_val_l = mx.array(0.0)
        if use_rep:
            proj.update(p_params)
            rep_l, _, _ = compute_span_rep_kd(h, rep_idx, rep_ht, rep_val, proj)
            total = total + rep_weight * rep_l
            rep_val_l = rep_l
        return total, (ce_mean, kl_mean, rep_val_l)

    def _replay_loss_fn(m_params, x_rp):
        model.update(m_params)
        h, e_eff = model.forward_hidden(x_rp, use_checkpoint=True)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        return mx.mean(nn.losses.cross_entropy(logits, x_rp[:, 1:], reduction="none"))

    vg_br = mx.value_and_grad(_bridge_loss_fn, argnums=(0, 1) if use_rep else 0)
    vg_rp = mx.value_and_grad(_replay_loss_fn, argnums=0)

    print(f"\n[{_ts()}] === START ARM: {arm} | steps={total_steps} ({epochs} ep x {N} wins + 33% replay) | use_kl={use_kl} use_rep={use_rep} ===")
    t0 = time.perf_counter()
    ce_hist, kl_hist, rep_hist = [], [], []

    for step in range(total_steps):
        idxs = order_all[step * b_br : (step + 1) * b_br]
        x_br = mx.array(cache["s_ids"][idxs].astype(np.int32), dtype=mx.int32)
        sync_m = mx.array(cache["sync_mask"][idxs], dtype=mx.uint8)
        kd_ids = mx.array(cache["kd_ids"][idxs].astype(np.int32), dtype=mx.int32)
        kd_probs = mx.array(cache["kd_probs"][idxs].astype(np.float32), dtype=mx.float32)
        kd_ent = mx.array(cache["kd_ent"][idxs].astype(np.float32), dtype=mx.float32)
        rep_idx = mx.array(cache["rep_s_idx"][idxs].astype(np.int32), dtype=mx.int32)
        rep_ht = mx.array(cache["rep_h_t_norm"][idxs].astype(np.float32), dtype=mx.float32)
        rep_val = mx.array(cache["rep_valid"][idxs], dtype=mx.uint8)

        rp_starts = rng_rp.integers(0, max_rp_start, size=b_rp)
        x_rp_np = np.stack([tr_replay[s : s + SEQ_LEN] for s in rp_starts], axis=0).astype(np.int32)
        x_rp = mx.array(x_rp_np, dtype=mx.int32)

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

        # Combine 2/3 bridge + 1/3 replay in FP32
        g_tot = tree_map(lambda a, b: (2.0 / 3.0) * a.astype(mx.float32) + (1.0 / 3.0) * b.astype(mx.float32), g_br, g_rp)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)
        master = opt.apply_gradients(g_tot, master)
        model.update(to_bf16(master))
        if use_rep:
            g_proj, _ = optim.clip_grad_norm(g_proj, 1.0)
            proj.update(proj_opt.apply_gradients(g_proj, p_fp32))
            mx.eval(master, model.state, opt.state, proj.state, proj_opt.state, gnorm)
        else:
            mx.eval(master, model.state, opt.state, gnorm)

        ce_hist.append(float(ce_br.item()))
        kl_hist.append(float(kl_br.item()))
        rep_hist.append(float(rep_l.item()))

        if (step + 1) % 150 == 0 or step == 0 or (step + 1) == total_steps:
            dt = time.perf_counter() - t0
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] {arm:17s} step={step+1:3d}/{total_steps} | "
                f"ce={np.mean(ce_hist[-50:]):.4f} kl={np.mean(kl_hist[-50:]):.4f} rep={np.mean(rep_hist[-50:]):.4f} | "
                f"gnorm={float(gnorm.item()):.3f} | RAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)

    # Save 100% pure BReC-DM6L-v2-50M weights (projector strictly discarded!) & reload fresh to verify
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
    ev["peak_ram_gb"] = peak_gb
    ev["final_ce_50"] = round(float(np.mean(ce_hist[-50:])), 4)
    ev["final_kl_50"] = round(float(np.mean(kl_hist[-50:])), 4)
    ev["final_rep_50"] = round(float(np.mean(rep_hist[-50:])), 4)
    sum_path.write_text(json.dumps(ev, indent=2))
    del reloaded
    gc.collect()
    mx.clear_cache()
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(CACHE_PATH)
    cache = {k: cache_npz[k] for k in cache_npz.files}
    print(f"[{_ts()}] Loaded M64 Bridge Cache: {cache['s_ids'].shape[0]} windows")

    # Reference evaluation of locked Base v0.18.0 (auto-cached)
    base_sum = OUT_ROOT / "base_v018_ref.json"
    if base_sum.exists():
        base_res = json.loads(base_sum.read_text())
    else:
        bm, _ = build_dm6l_v2_50m_model(vb_np, seq_len=SEQ_LEN, vocab_size=tok.get_vocab_size(), use_checkpoint=False)
        bm.load_weights(str(BASE_CKPT))
        bm.set_dtype(mx.bfloat16)
        mx.eval(bm.parameters())
        base_res = evaluate_pure_brec(bm, tok, vc, ve, lens_mx, label="base_v018")
        base_sum.write_text(json.dumps(base_res, indent=2))
        del bm
        gc.collect()
        mx.clear_cache()

    arms = ["control_ce", "prefix_bridge_kl", "brec_bridge_full"]
    results = {"base_v018": base_res}
    for arm in arms:
        results[arm] = run_arm(arm, cache, tr, vc, ve, tok, vb_np, lens_mx, epochs=args.epochs)

    (OUT_ROOT / "m64_summary.json").write_text(json.dumps(results, indent=2))

    # Print side-by-side summary table
    hdr = "| Arm | Params | Code 2K | Code 8K | Code 16K | Edu 2K | Algo ID | WT-103 BPB | LAMBADA | ARC-E (BN) | SciQ | WG | HS-1k (BN) | PIQA |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for k in ("base_v018", "control_ce", "prefix_bridge_kl", "brec_bridge_full"):
        r = results[k]
        i, pub = r["internal"], r["public"]
        rows.append(
            f"| `{k}` | `{r['params']/1e6:.2f}M` | `{i['code_2k_full']:.4f}` | `{i['code_8k_512kb']:.4f}` | "
            f"`{i['code_16k_512kb']:.4f}` | `{i['edu_2k_full']:.4f}` | `{i['algo_id_1500m']:.1f}%` | "
            f"`{pub['wikitext103_bpb']:.4f}` | `{pub['lambada_em']:.1f}%` | "
            f"`{pub['arc_easy_acc']:.1f}%` (`{pub['arc_easy_bnorm']:.1f}%`) | `{pub['sciq_acc']:.1f}%` | "
            f"`{pub['winogrande_acc']:.1f}%` | `{pub['hellaswag_acc']:.1f}%` (`{pub['hellaswag_bnorm']:.1f}%`) | `{pub['piqa_acc']:.1f}%` |"
        )
    report = "# Milestone 64 — BReC-Bridge Controlled 3-Arm Proof\n\n" + "\n".join(rows) + "\n"
    (OUT_ROOT / "M64_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
