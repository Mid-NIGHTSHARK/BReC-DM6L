"""
Milestone 49 — Three-Part Pre-50M Research Sprint (~18 min total GPU on M4 Max):
  Part A (~2 min, zero training): Extreme Zero-Shot Context Ceiling (1K -> 4K -> 8K -> 16K -> 32K)
         on saved BReC-DM6L-18M + SFT v3 (24_brec_dm6l_18m_sftv3): Distractor Needle EM up to 32 KB
         (16x beyond 2 KB training!) + matched 512 KB val_code/val_edu BPB up to 16 KB (8x).
  Part B (~13 min GPU): Markov Tape-Popping OOD Generalization Proof on BReC-DM6L-18M (1,200 steps,
         strictly 1-4 digits & 1-4 hops + 45% replay + 16% <=1.65KB KV retrieval), evaluated zero-shot
         on ID (3-4), OOD (6-8d / 6-9h), AND EXTREME OOD (10-12d / 10-12h) + 8 KB Distractor Needle.
  Part C (~45s, zero training): 50M (CharHead-16k) Hardware & Speed Preflight Matrix comparing
         DM6L-50M-d768 (6L, 2.4MB 8K KV!), DM6L-50M-d896 (6L), and DM8L-50M-d768 (8L), plus
         uncheckpointed vs checkpointed 18M throughput.
Writes runs/m25_overnight/M49_PRE50M_RESEARCH.md and runs/m25_overnight/m49_summary.json.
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
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.brec_dm6l_18m import build_dm6l_18m_engine, build_dm6l_18m_model
from brec.eval_v2 import _eval_shard_bpb, bench_compiled_decode_v2
from brec.fair_hybrid import FairHybridConfig
from brec.fair_hybrid_fg2 import FairHybridFG2DenseModel, StaticFairHybridFG2Engine
from brec.markov_cot import build_markov_cot_windows, eval_markov_ood_suite
from brec.posttrain_v3 import MixedPosttrainLoader, eval_distractor_needle_v3
from scripts.run_m47_dm6l_18m_500m import load_500mb_mc8k_data


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def run_part_a_extreme_context(tok, ve, vc, vb_np, lens_np, train_seq_len: int) -> Dict[str, Any]:
    print(f"\n[{_ts()}] === PART A: EXTREME ZERO-SHOT CONTEXT CEILING (1K -> 32K) ON BReC-DM6L-18M + SFT v3 ===")
    ckpt = Path("runs/m25_overnight/24_brec_dm6l_18m_sftv3/model.safetensors")
    model, _ = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)
    model.load_weights(str(ckpt))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    # 1. Matched 512 KB BPB from 2K -> 4K -> 8K -> 16K (8x beyond 2 KB training!)
    max_16k_c = min(32, len(vc) // (train_seq_len * 8))
    max_16k_e = min(32, len(ve) // (train_seq_len * 8))
    c_sl = vc[: max_16k_c * train_seq_len * 8]
    e_sl = ve[: max_16k_e * train_seq_len * 8]
    bpb_curve = {}
    for tag, mult, bs in [("2K", 1, 8), ("4K", 2, 4), ("8K", 4, 2), ("16K", 8, 1)]:
        L = train_seq_len * mult
        rc = _eval_shard_bpb(model, c_sl, lens_mx, L, batch_size=bs, max_seqs=0)["bpb"]
        re = _eval_shard_bpb(model, e_sl, lens_mx, L, batch_size=bs, max_seqs=0)["bpb"]
        bpb_curve[tag] = {"code": rc, "edu": re, "tok_len": L}
        print(f"  [Matched 512KB {tag:3s} (L={L:4d} tok)] Code={rc:.4f} | Edu={re:.4f}")

    # 2. Hard Mid-Document Distractor Needle up to 32 KB (16x beyond 2 KB training!)
    eng = build_dm6l_18m_engine(model, global_cap=12288)
    dn_1_8 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024, 4096, 8192), n_trials=24, seed=9901)
    dn_16_32 = eval_distractor_needle_v3(eng, tok, contexts_bytes=(16384, 32768), n_trials=16, seed=9902)
    dn_all = {**dn_1_8, **dn_16_32}
    for k, v in dn_all.items():
        print(f"  [Distractor Needle {k:3s}] Greedy EM={v['greedy_em_pct']:5.1f}% | DigitAcc={v['digit_acc_pct']:5.1f}% (n={v['n_trials']})")

    del model, eng
    gc.collect()
    mx.clear_cache()
    return {"bpb_2k_to_16k": bpb_curve, "distractor_needle_1k_to_32k": dn_all}


def run_part_b_markov_cot(
    tok, tr, ve, vc, vb_np, lens_np, train_seq_len: int, out_dir: Path, total_steps: int = 1200, seed: int = 42
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP Part B (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    print(f"\n[{_ts()}] === PART B: MARKOV TAPE-POPPING OOD CoT ON BReC-DM6L-18M (1,200 steps, 1-4d/1-4h train) ===")
    sft_w, rep_w = build_markov_cot_windows(tok, tr, seq_len=train_seq_len, n_sft_windows=12000, seed=49001)
    loader = MixedPosttrainLoader(sft_w, rep_w, lens_np, replay_frac=0.45, seed=seed)

    base_ckpt = Path("runs/m25_overnight/22_brec_dm6l_18m_500m/model.safetensors")
    model, cfg = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)
    model.load_weights(str(base_ckpt))
    master_params = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(master_params, model.parameters())

    micro_b, grad_accum = 8, 2
    warmup = max(40, int(0.05 * total_steps))
    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size, peak_lr=5.0e-4, adam_lr=3.0e-4,
        total_steps=total_steps, warmup_steps=warmup, min_ratio=0.05, muon_wd=0.04, adam_wd=0.05,
    )
    opt.init(master_params)
    mx.eval(opt.state)
    inv_accum = 1.0 / float(grad_accum)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2])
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
            bytes_seen += bm
            bpb_s += float(bpm.item())
            acc_g = to_fp32(gm) if acc_g is None else tree_map(lambda a, b: a + b.astype(mx.float32), acc_g, gm)
            mx.eval(acc_g)
        master_params, gn, lr = c_apply(master_params, acc_g)
        mx.eval(master_params, model.state, opt.state, gn, lr)
        if step == 0 or (step + 1) % 300 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            c64 = _eval_shard_bpb(model, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=64)["bpb"]
            print(f"  [{_ts()}] markov_cot step={step:4d}/{total_steps} | {bytes_seen/1e6:4.1f} MB | lr={float(lr.item()):.5f} | tr_bpb={bpb_s/grad_accum:.4f} | Code64={c64:.4f} | {bytes_seen/dt:,.0f} B/s")

    total_sec = time.perf_counter() - t0
    saver, _ = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)
    saver.update(master_params)
    mx.eval(saver.parameters())
    ckpt_path = out_dir / "model.safetensors"
    saver.save_weights(str(ckpt_path))

    reloaded, _ = build_dm6l_18m_model(vb_np, seq_len=train_seq_len)
    reloaded.load_weights(str(ckpt_path))
    reloaded.set_dtype(mx.bfloat16)
    mx.eval(reloaded.parameters())

    eng = build_dm6l_18m_engine(reloaded, global_cap=4096)
    markov_eval = eval_markov_ood_suite(eng, tok, n_per_task=40, seed=88801)
    dn_8k = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024, 4096, 8192), n_trials=24, seed=9901)
    c_full = _eval_shard_bpb(reloaded, vc, lens_mx, train_seq_len, batch_size=8, max_seqs=0)["bpb"]
    e_full = _eval_shard_bpb(reloaded, ve, lens_mx, train_seq_len, batch_size=8, max_seqs=0)["bpb"]

    res = {
        "total_min": round(total_sec / 60.0, 1),
        "code_2k_full": c_full,
        "edu_2k_full": e_full,
        "distractor_needle": dn_8k,
        "markov_ood": markov_eval,
    }
    sum_path.write_text(json.dumps(res, indent=2))
    for sp, v in markov_eval.items():
        print(f"  [Markov {sp:13s}] ADD={v['pop_add_em']:5.1f}% | MOD={v['pop_mod_em']:5.1f}% | TRACE={v['pop_trace_em']:5.1f}% | Mean={v['mean_em']:5.1f}%")
    print(f"  [Retention] Code2K={c_full:.4f} | Edu2K={e_full:.4f} | Distractor 1K/4K/8K={dn_8k['1K']['greedy_em_pct']}%/{dn_8k['4K']['greedy_em_pct']}%/{dn_8k['8K']['greedy_em_pct']}%")

    del model, saver, reloaded, master_params, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return res


def _bench_candidate(name: str, model, use_ckpt: bool, vocab_size: int, seq_len: int, bpt: float, is_8l: bool = False) -> Dict[str, Any]:
    mx.clear_cache()
    mx.reset_peak_memory()
    model.cfg.use_checkpoint = use_ckpt
    part = summarize_optimizer_partition(model.trainable_parameters(), vocab_size)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    lens_mx = mx.ones((vocab_size,), dtype=mx.int32) * 3
    opt, _, _, _ = build_v2_multi_optimizer(vocab_size, 1.5e-3, 1.0e-3, 100, 10)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=use_ckpt)[:2])
    def _micro(x):
        (loss, bpb), g = vg(model, x)
        return loss, bpb, g
    def _apply(mp, g):
        g, _ = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, mp)
        model.update(to_bf16(nm))
        return nm
    c_grad = mx.compile(_micro, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(_apply, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    x = mx.random.randint(0, vocab_size, (8, seq_len), dtype=mx.int32)
    # 2 warmup steps (2x micro-batch accum = B=16 parity)
    for _ in range(2):
        l0, b0, g0 = c_grad(x); mx.eval(l0, b0, g0)
        l1, b1, g1 = c_grad(x); mx.eval(l1, b1, g1)
        master = c_apply(master, tree_map(lambda a, b: 0.5 * (a.astype(mx.float32) + b.astype(mx.float32)), g0, g1))
        mx.eval(master, model.state, opt.state)

    n_steps = 6
    t0 = time.perf_counter()
    for _ in range(n_steps):
        l0, b0, g0 = c_grad(x); mx.eval(l0, b0, g0)
        l1, b1, g1 = c_grad(x); mx.eval(l1, b1, g1)
        master = c_apply(master, tree_map(lambda a, b: 0.5 * (a.astype(mx.float32) + b.astype(mx.float32)), g0, g1))
        mx.eval(master, model.state, opt.state)
    dt = time.perf_counter() - t0
    train_bps = (n_steps * 16 * (seq_len - 1) * bpt) / max(1e-6, dt)
    peak_gb = mx.get_peak_memory() / (1024 ** 3)

    # Decode speed at 8 KB (~1552 prompt tokens)
    eng = StaticFairHybridFG2Engine(model, global_cap=2048) if is_8l else StaticBReCDM6LEngine(model, global_cap=2048)
    ids_p = mx.random.randint(0, vocab_size, (1, 1552), dtype=mx.int32)
    lp, st = eng.prefill(ids_p)
    nxt = int(mx.argmax(lp[0, -1, :]).item())
    for _ in range(16):
        nxt = int(mx.argmax(eng.decode_one(nxt, st)).item())

    t_pre = time.perf_counter()
    lp, st = eng.prefill(ids_p)
    nxt = int(mx.argmax(lp[0, -1, :]).item())
    prefill_ms = 1000.0 * (time.perf_counter() - t_pre)
    t_dec = time.perf_counter()
    for _ in range(127):
        nxt = int(mx.argmax(eng.decode_one(nxt, st)).item())
    dec_tps = 128.0 / max(1e-6, time.perf_counter() - t_dec)
    kv_8k = eng.live_kv_fp16_kb(1808)

    out = {
        "name": name, "params_m": round(part["total"] / 1e6, 2), "use_ckpt": use_ckpt,
        "peak_gb": round(peak_gb, 2), "train_bps": round(train_bps, 0),
        "est_hrs_per_1_5gb": round(1_500_000_000 / max(1.0, train_bps) / 3600.0, 2),
        "kv_8k_kb": kv_8k, "decode_8k_tps": round(dec_tps, 1), "prefill_8k_ms": round(prefill_ms, 2),
    }
    print(f"  [{name:24s} | ckpt={int(use_ckpt)}] {out['params_m']:5.2f}M | RAM={out['peak_gb']:4.2f} GB | Train={out['train_bps']:7,.0f} B/s ({out['est_hrs_per_1_5gb']:4.2f}h/1.5GB) | KV={kv_8k:6.0f} KB | Dec={out['decode_8k_tps']:6.1f} tok/s ({out['prefill_8k_ms']:.1f}ms)")
    del model, master, opt, c_grad, c_apply, eng
    gc.collect()
    mx.clear_cache()
    return out


def run_part_c_50m_preflight() -> list:
    print(f"\n[{_ts()}] === PART C: 18M UNCHECKPOINTED & 50M (CharHead-16k) HARDWARE PREFLIGHT MATRIX ===")
    vb8 = np.full((8192, 16), 256, dtype=np.int32); vb8[:, 0] = 65
    vb16 = np.full((16384, 16), 256, dtype=np.int32); vb16[:, 0] = 65
    # With 16k vocab, BPT ~= 3.10 -> 2048 B ~= 672 tokens (10% shorter sequences than mc8k's 736!)
    rows = []

    # 1. 18M without checkpointing (check how much faster 18M actually is vs B0!)
    m18, _ = build_dm6l_18m_model(vb8, seq_len=736)
    rows.append(_bench_candidate("DM6L-18M (no_ckpt)", m18, False, 8192, 736, 2.785, is_8l=False))

    # 2. 50M Candidate A: 6L d=768, 12h/4kv, d_ffn=3584 (tiny 2,380 KB 8K KV!) — both no_ckpt & ckpt
    cfg_a = FairHybridConfig(
        name="dm6l-50m-d768", vocab_size=16384, max_token_bytes=16,
        d_char=24, char_hidden=384, id_rank=384, d_model=768, n_heads=12, n_kv_heads=4, d_ffn=3584, seq_len=672,
    )
    rows.append(_bench_candidate("DM6L-50M d768 6L (no_ck)", BReCDM6LModel(cfg_a, vb16, fg2_heads=8, fg2_d_head=32), False, 16384, 672, 3.10, is_8l=False))
    rows.append(_bench_candidate("DM6L-50M d768 6L (ckpt)", BReCDM6LModel(cfg_a, vb16, fg2_heads=8, fg2_d_head=32), True, 16384, 672, 3.10, is_8l=False))

    # 3. 50M Candidate B: 6L d=896, 14h/7kv, d_ffn=2688
    cfg_b = FairHybridConfig(
        name="dm6l-50m-d896", vocab_size=16384, max_token_bytes=16,
        d_char=24, char_hidden=448, id_rank=448, d_model=896, n_heads=14, n_kv_heads=7, d_ffn=2688, seq_len=672,
    )
    rows.append(_bench_candidate("DM6L-50M d896 6L (no_ck)", BReCDM6LModel(cfg_b, vb16, fg2_heads=8, fg2_d_head=32), False, 16384, 672, 3.10, is_8l=False))

    # 4. 50M Candidate C: 8L d=768, 12h/4kv, d_ffn=2560
    cfg_c = FairHybridConfig(
        name="dm8l-50m-d768", vocab_size=16384, max_token_bytes=16,
        d_char=24, char_hidden=384, id_rank=384, d_model=768, n_heads=12, n_kv_heads=4, d_ffn=2560, seq_len=672,
    )
    rows.append(_bench_candidate("DM8L-50M d768 8L (no_ck)", FairHybridFG2DenseModel(cfg_c, vb16, fg2_heads=8, fg2_d_head=32), False, 16384, 672, 3.10, is_8l=True))
    return rows


def main():
    t0 = time.perf_counter()
    dir_500, dir_250 = Path("data/mix_500mb"), Path("data/mix_250mb")
    out_root = Path("runs/m25_overnight")
    tok, tr, ve, vc, bpt, vb_np, lens_np = load_500mb_mc8k_data(dir_500, dir_250)
    train_seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    part_a = run_part_a_extreme_context(tok, ve, vc, vb_np, lens_np, train_seq_len)
    part_b = run_part_b_markov_cot(tok, tr, ve, vc, vb_np, lens_np, train_seq_len, out_root / "26_brec_dm6l_18m_markov_cot")
    part_c = run_part_c_50m_preflight()

    lines = [
        "# Milestone 49 — Pre-50M Research Sprint: 32 KB Ceiling, Markov OOD CoT, & 50M Hardware Matrix",
        f"*Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} (Mac Studio M4 Max)*",
        "",
        "## 1. Part A — Extreme Zero-Shot Context Scaling (`BReC-DM6L-18M + SFT v3`, Trained Strictly `<= 2 KB`)",
        "",
        "| Context Length | Multiple of Train | Matched 512 KB Code BPB | Matched 512 KB Edu BPB | Hard Mid-Doc Distractor Needle EM | Digit Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, mult_s in [("1K", "0.5×"), ("2K", "1×"), ("4K", "2×"), ("8K", "4×"), ("16K", "8×"), ("32K", "16×")]:
        bc = part_a["bpb_2k_to_16k"].get(tag, {})
        dn = part_a["distractor_needle_1k_to_32k"].get(tag, {})
        c_s = f"**{bc['code']:.4f}**" if "code" in bc else "—"
        e_s = f"{bc['edu']:.4f}" if "edu" in bc else "—"
        dn_s = f"**{dn['greedy_em_pct']:.1f}%**" if "greedy_em_pct" in dn else "—"
        da_s = f"{dn['digit_acc_pct']:.1f}%" if "digit_acc_pct" in dn else "—"
        lines.append(f"| **{tag}** | {mult_s} | {c_s} | {e_s} | {dn_s} | {da_s} |")

    lines += [
        "",
        "## 2. Part B — Markov Tape-Popping OOD Generalization (`BReC-DM6L-18M`, Trained `1–4` Digits / `1–4` Hops)",
        f"- Retention: `Code 2K = {part_b['code_2k_full']:.4f}`, `Edu 2K = {part_b['edu_2k_full']:.4f}`, "
        f"`Distractor Needle 1K/4K/8K = {part_b['distractor_needle']['1K']['greedy_em_pct']}% / {part_b['distractor_needle']['4K']['greedy_em_pct']}% / {part_b['distractor_needle']['8K']['greedy_em_pct']}%`",
        "",
        "| Evaluation Tier | POP_ADD EM | POP_MOD EM | POP_TRACE EM | Mean EM |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sp, lbl in [("id_3_4", "ID (3–4 digits / 3–4 hops)"), ("ood_6_9", "OOD (6–8 digits / 6–9 hops)"), ("extreme_10_12", "EXTREME OOD (10–12 digits / 10–12 hops)")]:
        v = part_b["markov_ood"][sp]
        lines.append(f"| **{lbl}** | **{v['pop_add_em']:.1f}%** | **{v['pop_mod_em']:.1f}%** | **{v['pop_trace_em']:.1f}%** | **{v['mean_em']:.1f}%** |")

    lines += [
        "",
        "## 3. Part C — `50M` (`CharHead-16k`) & Uncheckpointed `18M` M4 Max Hardware Preflight Matrix",
        "",
        "| Candidate Blueprint | Params | Ckpt | Peak RAM | Train Speed | Est. Time / 1.5 GB | 8 KB KV | Compiled BF16 Decode @ 8K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in part_c:
        lines.append(
            f"| **{r['name']}** | {r['params_m']:.2f}M | {r['use_ckpt']} | {r['peak_gb']:.2f} GB | {r['train_bps']:,.0f} B/s | "
            f"**{r['est_hrs_per_1_5gb']:.2f} hrs** | {r['kv_8k_kb']:,.0f} KB | **{r['decode_8k_tps']:.0f} tok/s** ({r['prefill_8k_ms']:.1f}ms) |"
        )

    md = "\n".join(lines) + "\n"
    (out_root / "M49_PRE50M_RESEARCH.md").write_text(md)
    (out_root / "m49_summary.json").write_text(json.dumps({"part_a": part_a, "part_b": part_b, "part_c": part_c}, indent=2))
    print("\n" + md)
    print(f"[{_ts()}] Milestone 49 complete in {(time.perf_counter()-t0)/60.0:.1f} min.")


if __name__ == "__main__":
    main()
