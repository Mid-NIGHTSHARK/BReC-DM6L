"""
Milestone 17 Flagship: BReC-v9.2 (MorphLoop-v2-18M, 17.99M Params, d=640, R=3 => 8 Eff Layers, 1 Global KV)
trained on 503.32 MB via FP32-Master + BF16-AMP + Moonlight-Scaled Muon!
  - Reuses data/mix_500mb/mc8k_v3/ & frozen data/mix_250mb/ validation shards (zero download/tokenize wait).
  - Checkpoints & evals at 50 MB, 125 MB, 251.66 MB (full-shard + 200 ID/OOD Algo), and 503.32 MB final.
  - Final 100% 4.19 MB eval + Depth X-Ray (R=1..4) + CharHead X-Ray + 200 ID/OOD Algo +
    Clean English/Python Fluency Probe (rep_penalty=1.12) + Multi-Context (512B/4KB/8KB) Live KV Benchmark!
"""
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import byte_level_token_to_bytes, extract_vocab_byte_tables
from brec.morphloop_v2 import (
    MorphLoopV2Config,
    MorphLoopV2Model,
    generate_morphloop_v2_kv_cached,
    step_morphloop_v2_kv,
)
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
try:
    from scripts.run_m11_morphchar_v4 import eval_algo_clean
    from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard
    from scripts.run_m15b_morphloop_v2 import _is_muon_v2_matrix, eval_v2_shard
except ModuleNotFoundError:
    from run_m11_morphchar_v4 import eval_algo_clean
    from run_m12_pareto import GeneralTokenLoader, load_token_shard
    from run_m15b_morphloop_v2 import _is_muon_v2_matrix, eval_v2_shard


def get_morphloop_18m_config(seq_len: int = 736) -> MorphLoopV2Config:
    return MorphLoopV2Config(
        name="morphloop-v2-18m",
        vocab_size=8192,
        max_token_bytes=12,
        d_char=24,
        char_hidden=320,   # 320 + 320 = 640 => 100% FULL RANK!
        id_rank=320,
        d_model=640,       # 1.67x wider than B0 -> ~32M untied capacity in 17.99M weights!
        n_heads=10,
        n_kv_heads=2,      # d_head = 64 -> IDENTICAL 0.19x KV-cache @ 8 KB as 6.66M model!
        d_ffn=2048,        # Exact power-of-2 Metal-SIMD optimal ReLU^2 MLP
        swa_window=128,    # O(1) fixed ring KV on 3 of 4 blocks
        n_loops=3,         # R=3 => 1 + 3*2 + 1 = 8 effective layers
        seq_len=seq_len,
        rope_theta=10000.0,
        mtp_heads=1,
        mtp_weight=0.5,
        tokenizer_tag="mc8k_v3",
    )


def _to_bf16(tree):
    return tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, tree)


def build_amp_morphloop_trainer(
    model: MorphLoopV2Model,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.05,
    muon_wd: float = 0.08,
):
    """FP32 Master Weights + FP32 Optimizer State + BF16 Forward/Backward Compiled Microbatch Trainer."""
    muon_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * min_lr_ratio),
        ],
        [warmup_steps],
    )
    adam_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, adam_lr, warmup_steps),
            optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * min_lr_ratio),
        ],
        [warmup_steps],
    )
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=muon_wd, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_v2_matrix])

    def loss_bf16(bf16_params, x):
        model.update(bf16_params)
        loss, bpb, _ = model.compute_loss(x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = mx.value_and_grad(loss_bf16)

    def micro_grad_amp(bf16_params, x: mx.array):
        (loss, bpb), g_bf16 = vg(bf16_params, x)
        return loss, bpb, g_bf16

    def apply_two_grads_fp32(g0_bf16, g1_bf16):
        grads = tree_map(lambda a, b: 0.5 * (a.astype(mx.float32) + b.astype(mx.float32)), g0_bf16, g1_bf16)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_amp)
    c_apply = mx.compile(apply_two_grads_fp32, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def step_amp_accum2(model, opt, c_grad, c_apply, x0: mx.array, x1: mx.array) -> Tuple[float, float, float]:
    """One exact FP32-master / BF16-compute 2-microbatch step with full FP32 master restoration."""
    p_fp32 = model.trainable_parameters()
    p_bf16 = _to_bf16(p_fp32)
    mx.eval(p_bf16)

    l0, bp0, g0 = c_grad(p_bf16, x0)
    mx.eval(l0, bp0, g0)
    l1, bp1, g1 = c_grad(p_bf16, x1)
    mx.eval(l1, bp1, g1)

    model.update(p_fp32)
    gnorm, cur_lr = c_apply(g0, g1)
    mx.eval(model.state, opt.state, gnorm, cur_lr)
    return 0.5 * (float(bp0.item()) + float(bp1.item())), float(gnorm.item()), float(cur_lr.item())


def sample_morphloop_clean(
    model: MorphLoopV2Model,
    e_eff: mx.array,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_bytes: int = 200,
    temperature: float = 0.7,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
    rep_window: int = 64,
) -> str:
    ids = list(tokenizer.encode(prompt).ids[-model.cfg.seq_len :])
    if not ids:
        ids = [0]
    h, cache = step_morphloop_v2_kv(model, e_eff, mx.array(ids, dtype=mx.int32)[None, :], cache=None, offset=0)
    logits = (h[:, -1, :] @ e_eff.T)[0].astype(mx.float32)
    mx.eval(logits, cache["global"], cache["coda"])

    offset = len(ids)
    gen_bytes = bytearray()
    history = list(ids)

    while len(gen_bytes) < max_new_bytes:
        l_np = np.asarray(logits, dtype=np.float64).copy()
        if rep_penalty > 1.0:
            for tid in set(history[-rep_window:]):
                l_np[tid] = (l_np[tid] / rep_penalty) if l_np[tid] > 0 else (l_np[tid] * rep_penalty)
        if temperature <= 0.0:
            nxt = int(np.argmax(l_np))
        else:
            l_np = l_np / temperature
            l_np -= np.max(l_np)
            probs = np.exp(l_np)
            probs /= np.sum(probs)
            order = np.argsort(-probs)
            cdf = np.cumsum(probs[order])
            cut = int(np.searchsorted(cdf, top_p)) + 1
            keep = order[: max(1, cut)]
            sub = probs[keep]
            sub /= sub.sum()
            nxt = int(np.random.choice(keep, p=sub))

        history.append(nxt)
        gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        if len(gen_bytes) >= max_new_bytes:
            break
        h, cache = step_morphloop_v2_kv(model, e_eff, mx.array([[nxt]], dtype=mx.int32), cache=cache, offset=offset)
        logits = (h[:, -1, :] @ e_eff.T)[0].astype(mx.float32)
        mx.eval(logits, cache["global"], cache["coda"])
        offset += 1

    return bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace")


def run_long_context_kv_benchmark_18m(
    ml_model: MorphLoopV2Model,
    mc_tok: Tokenizer,
    ref_dir: Path,
) -> Dict[str, Any]:
    print("\n========================================================================================")
    print("REAL M4 MAX LONG-CONTEXT KV-CACHE BENCHMARK: MorphLoop-v2-18M (BF16) vs B0-20M (512B/4KB/8KB)")
    print("========================================================================================")
    meta = json.loads((ref_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])
    b0 = DenseB0MuonRef(DenseB0RefConfig(seq_len=4096))
    b0_ckpt = Path("runs/m12a_b0_20m_muon_50m/model.safetensors")
    if b0_ckpt.exists():
        b0.load_weights(str(b0_ckpt))
    mx.eval(b0.parameters())

    # Fresh BF16 copy of MorphLoop-v2-18M so master FP32 weights remain untouched
    ml_bf16 = MorphLoopV2Model(ml_model.cfg, np.asarray(ml_model._vocab_bytes))
    ml_bf16.update(ml_model.parameters())
    ml_bf16.set_dtype(mx.bfloat16)
    mx.eval(ml_bf16.parameters())

    base_para = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. Sliding-window attention "
        "combined with a single pinned global memory bank prevents KV-cache memory from growing linearly across "
        "every layer during long-context Python and technical prose generation. "
    )
    results = {}
    print(f"  {'Context':8s} | {'Model':38s} | {'Live KV (FP16)':>14s} | {'Ratio vs B0':>11s} | {'Prefill':>8s} | {'Decode B/s':>10s}")
    print("  " + "-" * 102)
    for tag, target_b in [("512 B", 256), ("4096 B", 3840), ("8192 B", 7936)]:
        pr = (base_para * 40)[:target_b]
        _, _ = generate_morphloop_v2_kv_cached(ml_bf16, mc_tok, pr, max_new_bytes=256)
        r_ml = [generate_morphloop_v2_kv_cached(ml_bf16, mc_tok, pr, max_new_bytes=256)[1] for _ in range(2)]
        _, _ = generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)
        r_b0 = [generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)[1] for _ in range(2)]

        kv_ml = r_ml[0]["kv_fp16_kb"]
        kv_b0 = r_b0[0]["kv_fp16_kb"]
        bps_ml = float(np.median([r["decode_bytes_per_sec"] for r in r_ml]))
        bps_b0 = float(np.median([r["decode_bytes_per_sec"] for r in r_b0]))
        ratio = kv_ml / max(1e-6, kv_b0)
        print(f"  {tag:8s} | {'B0: Base-Fair-20M (FP32, 8 Global)':38s} | {kv_b0:11.1f} KB | {'1.00x':>11s} | {r_b0[0]['prefill_ms']:6.1f}ms | {bps_b0:10.1f}")
        print(f"  {tag:8s} | {'MorphLoop-v2-18M (BF16, 1 Global)':38s} | {kv_ml:11.1f} KB | {ratio:10.2f}x | {r_ml[0]['prefill_ms']:6.1f}ms | {bps_ml:10.1f}")
        results[tag] = {
            "b0_kv_kb": kv_b0,
            "ml_kv_kb": kv_ml,
            "kv_ratio": round(ratio, 3),
            "b0_bps": round(bps_b0, 1),
            "ml_bps": round(bps_ml, 1),
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_500mb")
    p.add_argument("--ref-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m17_v92_morphloop_v2_18m_500m")
    p.add_argument("--train-mb", type=float, default=503.32)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--peak-lr", type=float, default=1.6e-3)
    p.add_argument("--adam-lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mc_dir = data_dir / "mc8k_v3"
    ref_mc_dir = ref_dir / "mc8k_v3"
    c_meta = json.loads((mc_dir / "meta.json").read_text())
    tokenizer = Tokenizer.from_file(str(ref_mc_dir / "morphchar_8192.json"))

    train_arr = load_token_shard(str(mc_dir / "train.u16.bin"))
    val_edu_arr = load_token_shard(str(ref_mc_dir / "val_edu.u16.bin"))
    val_code_arr = load_token_shard(str(ref_mc_dir / "val_code.u16.bin"))
    train_bpt = float(c_meta["train"]["bpt"])

    seq_len = int(round((2048.0 / train_bpt) / 32.0) * 32)
    cfg = get_morphloop_18m_config(seq_len=seq_len)
    vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)

    model = MorphLoopV2Model(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(50, int(0.025 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    print("========================================================================================")
    print(f"MILESTONE 17 FLAGSHIP: BReC-v9.2 ({cfg.name}, d=640, R=3, 1 Global KV) @ {args.train_mb:.2f} MB")
    print(f"  Params={pc['total']/1e6:.2f}M (CharHead={pc['char_head']/1e6:.2f}M | Core4Blk={pc['core']/1e6:.2f}M | MTP={pc['mtp']/1e6:.2f}M)")
    print(f"  Mode=FP32-Master + BF16-AMP + Muon | seq_len={cfg.seq_len} (~{exact_b_per_seq:.0f} B) | eff_batch={eff_bytes_per_step/1024:.1f} KB/step | steps={total_steps}")
    print("========================================================================================")

    opt, c_grad, c_apply = build_amp_morphloop_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps, min_lr_ratio=0.05, muon_wd=0.08
    )

    eval_milestones = {}
    for mb, tag in [(50.33, "50mb"), (125.83, "125mb"), (251.66, "250mb")]:
        if mb < args.train_mb - 10.0:
            eval_milestones[max(1, int(round(mb * 1e6 / eff_bytes_per_step)) - 1)] = tag
    eval_milestones[total_steps - 1] = "final"

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    curve = []
    mid_250_rec = None

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        x1, b1 = loader.next_batch(args.micro_batch)
        tr_bpb_val, gnorm_val, cur_lr_val = step_amp_accum2(model, opt, c_grad, c_apply, x0, x1)
        bytes_seen += b0 + b1

        is_ms = step in eval_milestones
        if step == 0 or (step + 1) % 500 == 0 or is_ms:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(cur_lr_val, 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "grad_norm": round(gnorm_val, 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if is_ms:
                tag = eval_milestones[step]
                full_eval = tag in ("250mb", "final")
                max_s = 0 if full_eval else 64
                ve = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                vc = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                rec["milestone"] = tag
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if full_eval:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                if tag != "final":
                    model.save_weights(str(out_dir / f"ckpt_{tag}.safetensors"))
                if tag == "250mb":
                    a_id_250 = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_id", max_samples=200)
                    a_ood_250 = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_ood", max_samples=200)
                    rec["algo_id_em"] = a_id_250["exact_match"]
                    rec["algo_id_add"] = a_id_250["by_task"]["multi_digit_add"]
                    rec["algo_id_var"] = a_id_250["by_task"]["var_trace"]
                    rec["algo_ood_em"] = a_ood_250["exact_match"]
                    mid_250_rec = rec
                    print(
                        f"  [MILESTONE 250mb | step={step:4d} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f}] "
                        f"CodeFull={vc['full_bpb']:.4f} EduFull={ve['full_bpb']:.4f} | "
                        f"AlgoID={a_id_250['exact_match']*100:.1f}% (Add={a_id_250['by_task']['multi_digit_add']*100:.1f}%, "
                        f"Var={a_id_250['by_task']['var_trace']*100:.1f}%) OOD={a_ood_250['exact_match']*100:.1f}% | "
                        f"RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                    )
                else:
                    print(
                        f"  [MILESTONE {tag:5s} | step={step:4d} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f}] "
                        f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                        f"alpha={rec['char_alpha']:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                    )
                curve.append(rec)
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:6.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | alpha={rec['char_alpha']:.3f} | "
                    f"gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print(f"FINAL {args.train_mb:.2f} MB FULL-SHARD EVAL + DEPTH X-RAY (R=1..4) + CHAR X-RAY + ALGO")
    print("========================================================================================")
    ve_final = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len)
    vc_final = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len)
    ve_zc = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, zero_char=True, max_seqs=64)
    vc_zc = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, zero_char=True, max_seqs=64)
    ve_ze = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, zero_eid=True, max_seqs=64)
    vc_ze = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, zero_eid=True, max_seqs=64)

    depth_edu = {}
    depth_code = {}
    for r_val in (1, 2, 3, 4):
        depth_edu[f"R{r_val}"] = eval_v2_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r_val, max_seqs=64)["full_bpb"]
        depth_code[f"R{r_val}"] = eval_v2_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r_val, max_seqs=64)["full_bpb"]

    scales = [round(float(v), 3) for v in model.loop_step_scale.tolist()]
    injs = [round(float(v), 3) for v in model.loop_inj_gate.tolist()]
    print(f"  Train time={total_sec/60:.1f} min | char_alpha={float(model.char_alpha.item()):.4f} | step_scales={scales} | inj_gates={injs}")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f}")
    print(f"  Depth Scaling Edu64  : {depth_edu}")
    print(f"  Depth Scaling Code64 : {depth_code}")

    algo_id = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, ref_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples, R=3): {algo_id}")
    print(f"  Algo OOD (200 samples, R=3): {algo_ood}")

    print("\n  Clean Fluency Probe (temp=0.7, top_p=0.9, rep_penalty=1.12) + Speculative B/pass:")
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)
    fluency_prompts = [
        ("english_1", "Water is essential for life because"),
        ("english_2", "The solar system consists of the Sun and"),
        ("story", "Once upon a time, a small bird flew over"),
        ("python_1", "def binary_search(arr, target):\n    left, right ="),
    ]
    demos = {}
    for tag, pr in fluency_prompts:
        txt = sample_morphloop_clean(model, e_eff, tokenizer, pr, max_new_bytes=180, temperature=0.7, rep_penalty=1.12)
        _, spec_st = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.0, use_speculative=True)
        demos[tag] = {"text": txt, "spec_stats": spec_st}
        print(f"    [{tag:9s} | spec={spec_st['bytes_per_pass']:.2f} B/pass]: {pr}{txt.replace(chr(10), '\\n')}")

    kv_bench = run_long_context_kv_benchmark_18m(model, tokenizer, ref_dir)

    print("\n===============================================================================================================")
    print("FLAGSHIP SCALING SCORECARD: MorphLoop-v2 (7M -> 18M) vs MorphChar-v4 (7M -> 27M), B0 (19M), & B1 (37M)")
    print("===============================================================================================================")
    print(f"  {'Model':38s} | {'Data':>5s} | {'Params':>6s} | {'KV@8K':>6s} | {'RAM GB':>6s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s} | {'AddEM':>6s} | {'OOD EM':>6s}")
    print("  " + "-" * 126)
    print(f"  {'B0: Base-Fair-20M (16k BPE, AdamW)':38s} | {'252MB':>5s} | {'19.18M':>6s} | {'1.00x':>6s} | {'3.99':>6s} | {'0.9286':>8s} | {'1.4730':>7s} | {'23.0%':>6s} | {'0.0%':>6s} | {'11.5%':>6s}")
    print(f"  {'B1: Base-Fair-36M (16k BPE, AdamW)':38s} | {'252MB':>5s} | {'37.11M':>6s} | {'1.25x':>6s} | {'5.65':>6s} | {'0.8877':>8s} | {'1.4369':>7s} | {'20.5%':>6s} | {'0.0%':>6s} | {'7.0%':>6s}")
    print(f"  {'BReC-v8.1: MorphChar-v4-7M (4 Glob)':38s} | {'252MB':>5s} | {'6.74M':>6s} | {'0.54x':>6s} | {'3.57':>6s} | {'0.9030':>8s} | {'1.4804':>7s} | {'72.5%':>6s} | {'97.1%':>6s} | {'15.5%':>6s}")
    print(f"  {'BReC-v9.1: MorphLoop-v2-7M (1 Glob)':38s} | {'252MB':>5s} | {'6.66M':>6s} | {'0.19x':>6s} | {'3.82':>6s} | {'0.8910':>8s} | {'1.4643':>7s} | {'78.5%':>6s} | {'100.0%':>6s} | {'11.5%':>6s}")
    print(f"  {'BReC-v8.2: MorphChar-v4-27M (5 Glob)':38s} | {'503MB':>5s} | {'27.00M':>6s} | {'0.79x':>6s} | {'4.65':>6s} | {'0.7358':>8s} | {'1.3180':>7s} | {'80.0%':>6s} | {'100.0%':>6s} | {'18.5%':>6s}")
    if mid_250_rec is not None:
        print(
            f"  {'BReC-v9.2: MorphLoop-v2-18M (Midpt)':38s} | {'252MB':>5s} | {pc['total']/1e6:5.2f}M | "
            f"{kv_bench['8192 B']['kv_ratio']:5.2f}x | {peak_gb:6.2f} | {mid_250_rec['val_code_full']:8.4f} | "
            f"{mid_250_rec['val_edu_full']:7.4f} | {mid_250_rec['algo_id_em']*100:5.1f}% | "
            f"{mid_250_rec['algo_id_add']*100:5.1f}% | {mid_250_rec['algo_ood_em']*100:5.1f}%"
        )
    print(
        f"  {'BReC-v9.2: MorphLoop-v2-18M (Final)':38s} | {f'{args.train_mb:.0f}MB':>5s} | {pc['total']/1e6:5.2f}M | "
        f"{kv_bench['8192 B']['kv_ratio']:5.2f}x | {peak_gb:6.2f} | {vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f} | "
        f"{algo_id['exact_match']*100:5.1f}% | {algo_id['by_task']['multi_digit_add']*100:5.1f}% | {algo_ood['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb": round(peak_gb, 3),
        "scaling_curve": curve,
        "val_edu": ve_final,
        "val_code": vc_final,
        "depth_scaling": {"edu64": depth_edu, "code64": depth_code},
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "step_scales": scales,
            "inj_gates": injs,
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
        "kv_bench": kv_bench,
    }
    (out_dir / "summary_m17.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
