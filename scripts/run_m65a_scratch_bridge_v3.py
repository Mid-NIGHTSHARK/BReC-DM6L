"""
Milestone 65A — BReC-Bridge v3 Zero-Inertia From-Scratch Proof on BReC-DM6L-v2-9M (~10 min):
Tests two clean mathematical upgrades reusing data/m64_bridge_cache/bridge_cache.npz:
  1. tau=1.0 Confidence-Gated Support-Restricted Conditional PrefixBridge-KL (zero temperature fight)
  2. Penultimate h_g4 Span-RepKD (after engram_g4, before local_5 -> decouples geometry from logits)
Compares 4 identical-seed random-init 9M-v2 arms across Epoch 1 (single-pass), Epoch 2, and Epoch 3
on strictly held-out Code 2K/8K, Edu 2K, and external WikiText-103 BPB.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.brec_bridge import RepKDProjector, compute_span_rep_kd
from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel
from brec.fair_hybrid import FairHybridConfig
from brec.morphloop import make_swa_mask
from brec.public_eval import eval_wikitext103_bpb
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import CACHE_PATH, SEQ_LEN, eval_shard_bpb_exact

OUT_ROOT = Path("runs/m65a_bridge_v3_scratch")


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def build_9m_v2_mc16k(vb_np: np.ndarray, vocab_size: int = 16384) -> Tuple[BReCDM6LV250MModel, FairHybridConfig]:
    cfg = FairHybridConfig(
        name="brec-dm6l-v2-9m-mc16k",
        vocab_size=vocab_size,
        max_token_bytes=16,
        d_char=16,
        char_hidden=192,
        id_rank=192,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ffn=1024,
        swa_window=128,
        seq_len=SEQ_LEN,
        use_checkpoint=False,
    )
    m = BReCDM6LV250MModel(
        cfg,
        vb_np,
        fg2_heads=4,
        fg2_d_head=32,
        fg2_chunk_size=32,
        engram_d_emb_head=12,
        engram_bigram_sizes=(16381, 16369, 16363, 16349),
        engram_trigram_sizes=(32749, 32719, 32717, 32713),
    )
    return m, cfg


def forward_hidden_and_g4(model: BReCDM6LV250MModel, token_ids: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
    """Exact forward pass returning (core_norm(h_final), e_eff, h_after_engram_g4)."""
    B, L = token_ids.shape
    e_eff = model.compute_effective_embeddings()
    x = e_eff[token_ids]
    swa_mask = make_swa_mask(L, model.cfg.swa_window, dtype=x.dtype)

    h, v0 = model.local_0(x, swa_mask=swa_mask, return_v=True)
    h = model.fg2_branch(h)
    h = model.local_1(h, swa_mask=swa_mask, v0=v0)

    gk, gv = model._build_global_kv_nope(h, v0)
    sk = mx.broadcast_to(model.sink_k.astype(gk.dtype), (B, gk.shape[1], 1, gk.shape[3]))
    sv = mx.broadcast_to(model.sink_v.astype(gv.dtype), (B, gv.shape[1], 1, gv.shape[3]))
    k_all = mx.concatenate([sk, gk], axis=2)
    v_all = mx.concatenate([sv, gv], axis=2)

    row = mx.arange(L)[:, None]
    col = mx.arange(L + 1)[None, :]
    g_mask = mx.where(col <= (row + 1), mx.array(0.0, dtype=x.dtype), mx.array(-1e9, dtype=x.dtype))[None, None, :, :]
    log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

    h = model.global_2(h, k_all, v_all, g_mask, log_pos)
    h = model.engram_g2(h, token_ids)
    h = model.local_3(h, swa_mask=swa_mask, v0=v0)
    h = model.global_4(h, k_all, v_all, g_mask, log_pos)
    h_g4 = model.engram_g4(h, token_ids)
    h_final = model.local_5(h_g4, swa_mask=swa_mask, v0=v0)
    return model.core_norm(h_final), e_eff, h_g4


def compute_conf_cond_kl_tau1(
    logits_f32: mx.array,
    kd_ids: mx.array,
    kd_probs_t15: mx.array,
    sync_mask: mx.array,
) -> mx.array:
    """
    tau=1.0 Confidence-Gated Support-Restricted Conditional PrefixBridge-KL:
      - Re-sharpens cached tau=1.5 probs -> tau=1.0 via p1 ~ p15^1.5 (zero temperature fight w/ CE)
      - Computes student log_softmax strictly inside teacher top-24 support (zero tail gradient)
      - Gates per-token weight by teacher confidence sigmoid(2.0 - H_T)
    """
    valid_k = kd_probs_t15 > 1e-7
    p1_raw = mx.where(valid_k, mx.power(mx.maximum(kd_probs_t15, 1e-8), 1.5), mx.array(0.0, dtype=mx.float32))
    p1 = p1_raw / mx.maximum(mx.sum(p1_raw, axis=-1, keepdims=True), 1e-8)
    ent1 = -mx.sum(mx.where(valid_k, p1 * mx.log(mx.maximum(p1, 1e-8)), mx.array(0.0, dtype=mx.float32)), axis=-1)

    g_logits = mx.take_along_axis(logits_f32, kd_ids, axis=-1)
    g_masked = mx.where(valid_k, g_logits, mx.array(-1e9, dtype=mx.float32))
    log_p_cond = g_masked - mx.logsumexp(g_masked, axis=-1, keepdims=True)
    ce_cond = -mx.sum(mx.where(valid_k, p1 * log_p_cond, mx.array(0.0, dtype=mx.float32)), axis=-1)
    kl_tok = mx.maximum(ce_cond - ent1, 0.0)

    w = sync_mask.astype(mx.float32) * mx.sigmoid(2.0 - ent1)
    return mx.sum(kl_tok * w) / mx.maximum(mx.sum(w), 1.0)


def run_scratch_arm(
    arm: str,
    cache: Dict[str, np.ndarray],
    vc: np.ndarray,
    ve: np.ndarray,
    tok,
    vb_np: np.ndarray,
    lens_mx: mx.array,
    use_kl: bool,
    use_g4_rep: bool,
    epochs: int = 3,
    batch_size: int = 8,
    kl_weight: float = 0.50,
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
    mx.random.seed(6501)
    model, cfg = build_9m_v2_mc16k(vb_np, vocab_size=tok.get_vocab_size())
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    # Step-0 exact parity check between forward_hidden_and_g4 and model.forward_hidden
    x_chk = mx.array(cache["s_ids"][:1].astype(np.int32), dtype=mx.int32)
    h1, e1, hg4 = forward_hidden_and_g4(model, x_chk)
    h2, e2 = model.forward_hidden(x_chk, use_checkpoint=False)
    diff = float(mx.max(mx.abs(h1 - h2)).item())
    assert diff < 1e-3, f"forward_hidden_and_g4 mismatch: {diff}"

    N = cache["s_ids"].shape[0]
    steps_per_ep = N // batch_size
    total_steps = steps_per_ep * epochs
    warmup_steps = min(45, total_steps // 10)
    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, 2.0e-3, 1.2e-3, total_steps, warmup_steps)
    opt.init(master)
    mx.eval(opt.state)

    proj = RepKDProjector(d_student=cfg.d_model, d_teacher=2560) if use_g4_rep else None
    proj_opt = optim.AdamW(learning_rate=1.0e-3, weight_decay=0.01) if use_g4_rep else None
    if use_g4_rep:
        mx.eval(proj.parameters())
        proj_opt.init(proj.trainable_parameters())
        mx.eval(proj_opt.state)

    rng = np.random.default_rng(6502)
    order_all = np.concatenate([rng.permutation(N) for _ in range(epochs)])

    def _loss_fn(m_params, p_params, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val):
        model.update(m_params)
        h, e_eff, h_g4 = forward_hidden_and_g4(model, x_br)
        logits = (h[:, :-1, :] @ e_eff.T).astype(mx.float32)
        ce_mean = mx.mean(nn.losses.cross_entropy(logits, x_br[:, 1:], reduction="none"))
        total = ce_mean

        kl_l = mx.array(0.0)
        if use_kl:
            kl_l = compute_conf_cond_kl_tau1(logits, kd_ids, kd_probs, sync_m)
            total = total + kl_weight * kl_l

        rep_l = mx.array(0.0)
        if use_g4_rep:
            proj.update(p_params)
            rep_l, _, _ = compute_span_rep_kd(h_g4, rep_idx, rep_ht, rep_val, proj)
            total = total + rep_weight * rep_l

        return total, (ce_mean, kl_l, rep_l)

    vg = mx.value_and_grad(_loss_fn, argnums=(0, 1) if use_g4_rep else 0)
    print(f"\n[{_ts()}] === START {arm} | params={model.count_parameters()['total']/1e6:.2f}M | steps={total_steps} ({epochs} ep x B={batch_size}) | kl={use_kl} g4_rep={use_g4_rep} ===")
    t0 = time.perf_counter()
    curve = {}

    for step in range(total_steps):
        idxs = order_all[step * batch_size : (step + 1) * batch_size]
        x_br = mx.array(cache["s_ids"][idxs].astype(np.int32), dtype=mx.int32)
        sync_m = mx.array(cache["sync_mask"][idxs], dtype=mx.uint8)
        kd_ids = mx.array(cache["kd_ids"][idxs].astype(np.int32), dtype=mx.int32)
        kd_probs = mx.array(cache["kd_probs"][idxs].astype(np.float32), dtype=mx.float32)
        rep_idx = mx.array(cache["rep_s_idx"][idxs].astype(np.int32), dtype=mx.int32)
        rep_ht = mx.array(cache["rep_h_t_norm"][idxs].astype(np.float32), dtype=mx.float32)
        rep_val = mx.array(cache["rep_valid"][idxs], dtype=mx.uint8)

        m_bf16 = model.trainable_parameters()
        p_fp32 = proj.trainable_parameters() if use_g4_rep else None

        if use_g4_rep:
            (l_tot, (ce_l, kl_l, rep_l)), (g_m, g_p) = vg(m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val)
            g_m, gnorm = optim.clip_grad_norm(to_fp32(g_m), 1.0)
            master = opt.apply_gradients(g_m, master)
            model.update(to_bf16(master))
            g_p, _ = optim.clip_grad_norm(g_p, 1.0)
            proj.update(proj_opt.apply_gradients(g_p, p_fp32))
            mx.eval(master, model.state, opt.state, proj.state, proj_opt.state, ce_l, kl_l, rep_l, gnorm)
        else:
            (l_tot, (ce_l, kl_l, rep_l)), g_m = vg(m_bf16, p_fp32, x_br, sync_m, kd_ids, kd_probs, rep_idx, rep_ht, rep_val)
            g_m, gnorm = optim.clip_grad_norm(to_fp32(g_m), 1.0)
            master = opt.apply_gradients(g_m, master)
            model.update(to_bf16(master))
            mx.eval(master, model.state, opt.state, ce_l, kl_l, rep_l, gnorm)

        if (step + 1) % steps_per_ep == 0:
            ep = (step + 1) // steps_per_ep
            c64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=SEQ_LEN, max_seqs=64, batch_size=8)
            e64 = eval_shard_bpb_exact(model, ve, lens_mx, seq_len=SEQ_LEN, max_seqs=64, batch_size=8)
            curve[f"ep{ep}"] = {"code64": round(c64, 4), "edu64": round(e64, 4)}
            print(
                f"  [{_ts()}] {arm:24s} [EP {ep}/{epochs}] step={step+1:3d}/{total_steps} | "
                f"ce={float(ce_l.item()):.3f} kl={float(kl_l.item()):.3f} rep={float(rep_l.item()):.3f} | "
                f"HeldOut Code64={c64:.4f} Edu64={e64:.4f} | RAM={mx.get_peak_memory()/1e9:.2f} GB"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    ckpt_path = arm_dir / "model.safetensors"
    model.update(master)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    del model, master, opt, proj, proj_opt
    gc.collect()
    mx.clear_cache()

    reloaded, _ = build_9m_v2_mc16k(vb_np, vocab_size=tok.get_vocab_size())
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    c2k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=SEQ_LEN, max_seqs=0, batch_size=8)
    e2k = eval_shard_bpb_exact(reloaded, ve, lens_mx, seq_len=SEQ_LEN, max_seqs=0, batch_size=8)
    c8k = eval_shard_bpb_exact(reloaded, vc, lens_mx, seq_len=2400, max_seqs=64, batch_size=2)
    wt = eval_wikitext103_bpb(reloaded, tok, lens_mx, seq_len=SEQ_LEN, batch_size=8)

    res = {
        "arm": arm,
        "params": reloaded.count_parameters()["total"],
        "train_min": train_min,
        "curve": curve,
        "code_2k_full": round(c2k, 4),
        "code_8k_512kb": round(c8k, 4),
        "edu_2k_full": round(e2k, 4),
        "wikitext103_bpb": round(float(wt["bpb"]), 4),
    }
    sum_path.write_text(json.dumps(res, indent=2))
    print(f"  [{_ts()}] DONE {arm} ({train_min:.1f}m): Code2K={c2k:.4f} | Code8K={c8k:.4f} | Edu2K={e2k:.4f} | WT-103={wt['bpb']:.4f}")
    del reloaded
    gc.collect()
    mx.clear_cache()
    return res


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tok, _, ve, vc, _, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cache_npz = np.load(CACHE_PATH)
    cache = {k: cache_npz[k] for k in cache_npz.files}

    specs = [
        ("m65a_scratch_ce", False, False),
        ("m65a_scratch_condkl_t1", True, False),
        ("m65a_scratch_g4_repkd", False, True),
        ("m65a_scratch_bridge_v3", True, True),
    ]
    results = {}
    for arm, ukl, urep in specs:
        results[arm] = run_scratch_arm(arm, cache, vc, ve, tok, vb_np, lens_mx, use_kl=ukl, use_g4_rep=urep)

    (OUT_ROOT / "m65a_summary.json").write_text(json.dumps(results, indent=2))
    hdr = "| Arm (9M-v2 From Scratch, 1.27M Tok) | Ep1 Code64 / Edu64 | Ep2 Code64 / Edu64 | Final Code 2K | Final Code 8K | Final Edu 2K | External WT-103 BPB |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [hdr, sep]
    for arm, _, _ in specs:
        r = results[arm]
        e1, e2 = r["curve"]["ep1"], r["curve"]["ep2"]
        rows.append(
            f"| `{arm}` | `{e1['code64']:.4f}` / `{e1['edu64']:.4f}` | `{e2['code64']:.4f}` / `{e2['edu64']:.4f}` | "
            f"`{r['code_2k_full']:.4f}` | `{r['code_8k_512kb']:.4f}` | `{r['edu_2k_full']:.4f}` | `{r['wikitext103_bpb']:.4f}` |"
        )
    report = "# Milestone 65A — BReC-Bridge v3 Zero-Inertia From-Scratch Proof (`9M-v2`, `1.27M` Tokens)\n\n" + "\n".join(rows) + "\n"
    (OUT_ROOT / "M65A_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
