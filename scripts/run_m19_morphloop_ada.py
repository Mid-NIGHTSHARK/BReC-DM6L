"""
Milestone 19: BReC-v10b (MorphLoop-Ada-7M, 6.67M Params) Controlled 50.33 MB Muon Race on M4 Max!
  - Trains with Mixed R=3 (75%) / R=4 (25%) Depth + Contiguous Anytime Supervision (R=1, R=2) +
    Self-Distilled Agreement Halting Head (1.15K params).
  - Evaluates:
      1. 100% Full-Shard 4.19 MB BPB + Depth Scaling X-Ray (R=1 -> R=2 -> R=3 -> R=4!).
      2. Adaptive Early-Exit Compute-vs-Quality Pareto Sweep (exit_thresh = 1.00 .. 0.60).
      3. 200 ID / 200 OOD Algo EM at BOTH R=3 AND R=4 (test-time extra thinking!).
      4. Real M4 Max Compiled Static Ring-Buffer KV Benchmark (512B / 4KB / 8KB) vs B0-20M
         measuring BOTH tok/s and B/s for Fused R=3 AND Adaptive Early-Exit!
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_ada import (
    MorphLoopAdaConfig,
    MorphLoopAdaModel,
    StaticMorphLoopEngine,
)
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard


def _is_muon_ada_matrix(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "loop_emb", "halt", "lm_head"):
        if skip in path:
            return False
    return True


def build_morphloop_ada_trainer(
    model: MorphLoopAdaModel,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
):
    muon_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
        ],
        [warmup_steps],
    )
    adam_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, adam_lr, warmup_steps),
            optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * 0.1),
        ],
        [warmup_steps],
    )
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_ada_matrix])

    def loss_r3(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True, include_anytime=True, n_loops_override=3)
        return loss, bpb

    def loss_r4(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True, include_anytime=True, n_loops_override=4)
        return loss, bpb

    vg_r3 = nn.value_and_grad(model, loss_r3)
    vg_r4 = nn.value_and_grad(model, loss_r4)

    def micro_grad_r3(x: mx.array):
        (loss, bpb), grads = vg_r3(model, x)
        return loss, bpb, grads

    def micro_grad_r4(x: mx.array):
        (loss, bpb), grads = vg_r4(model, x)
        return loss, bpb, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad_r3 = mx.compile(micro_grad_r3, inputs=[model.state], outputs=[model.state])
    c_grad_r4 = mx.compile(micro_grad_r4, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad_r3, c_grad_r4, c_apply


def eval_ada_shard(
    model: MorphLoopAdaModel,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    n_loops_override: Optional[int] = None,
    zero_char: bool = False,
    zero_eid: bool = False,
    max_seqs: int = 0,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    n_batches = n_seq // batch_size

    cum_nll = 0.0
    cum_bytes = 0.0
    bpb_64 = None
    for bi in range(n_batches):
        x = mx.array(windows[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        _, bpb, nb = model.compute_loss(
            x, tok_byte_lens_mx, include_mtp=False, include_anytime=False,
            n_loops_override=n_loops_override, zero_char=zero_char, zero_eid=zero_eid,
        )
        mx.eval(bpb, nb)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc
        if (bi + 1) * batch_size == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    return {
        "full_bpb": round(full_bpb, 4),
        "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4),
    }


def eval_adaptive_pareto(
    model: MorphLoopAdaModel,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    n_seqs: int = 32,
    thresholds=(1.00, 0.90, 0.80, 0.70, 0.60, 0.00),
) -> Dict[str, Dict[str, float]]:
    """Measures exact token-level adaptive exit Pareto frontier: avg_loops vs BPB & top-1 agreement with R=3."""
    windows = tok_arr[: n_seqs * seq_len].reshape(n_seqs, seq_len)
    stats = {th: {"nll": 0.0, "bytes": 0.0, "loops": 0.0, "agree": 0.0, "toks": 0.0} for th in thresholds}

    for bi in range(0, n_seqs, 8):
        x = mx.array(windows[bi : bi + 8], dtype=mx.int32)
        targets = x[:, 1:]
        b_lens = tok_byte_lens_mx[targets].astype(mx.float32)

        h3, loop_states, e_eff, swa_mask = model.forward_all_loops(x, n_loops_override=3)
        h1 = model.core_norm(model.coda(loop_states[0], swa_mask=swa_mask))
        h2 = model.core_norm(model.coda(loop_states[1], swa_mask=swa_mask))

        log1 = h1[:, :-1, :] @ e_eff.T
        log2 = h2[:, :-1, :] @ e_eff.T
        log3 = h3[:, :-1, :] @ e_eff.T

        ce1 = nn.losses.cross_entropy(log1, targets, reduction="none").astype(mx.float32)
        ce2 = nn.losses.cross_entropy(log2, targets, reduction="none").astype(mx.float32)
        ce3 = nn.losses.cross_entropy(log3, targets, reduction="none").astype(mx.float32)

        p1 = mx.sigmoid(model.halt_head(model.halt_norm(loop_states[0][:, :-1, :]))[:, :, 0].astype(mx.float32))
        p2 = mx.sigmoid(model.halt_head(model.halt_norm(loop_states[1][:, :-1, :]))[:, :, 1].astype(mx.float32))

        a1 = (mx.argmax(log1, axis=-1) == mx.argmax(log3, axis=-1)).astype(mx.float32)
        a2 = (mx.argmax(log2, axis=-1) == mx.argmax(log3, axis=-1)).astype(mx.float32)
        mx.eval(ce1, ce2, ce3, p1, p2, a1, a2, b_lens)

        ce1_n, ce2_n, ce3_n = np.asarray(ce1), np.asarray(ce2), np.asarray(ce3)
        p1_n, p2_n = np.asarray(p1), np.asarray(p2)
        a1_n, a2_n = np.asarray(a1), np.asarray(a2)
        nb = float(np.sum(np.asarray(b_lens)))
        nt = float(ce1_n.size)

        for th in thresholds:
            if th >= 1.0:
                ce_sel, lp_sel, ag_sel = ce3_n, np.full_like(ce3_n, 3.0), np.ones_like(a1_n)
            elif th <= 0.0:
                ce_sel, lp_sel, ag_sel = ce1_n, np.full_like(ce1_n, 1.0), a1_n
            else:
                exit1 = p1_n >= th
                exit2 = (~exit1) & (p2_n >= th)
                ce_sel = np.where(exit1, ce1_n, np.where(exit2, ce2_n, ce3_n))
                lp_sel = np.where(exit1, 1.0, np.where(exit2, 2.0, 3.0))
                ag_sel = np.where(exit1, a1_n, np.where(exit2, a2_n, 1.0))
            stats[th]["nll"] += float(np.sum(ce_sel))
            stats[th]["bytes"] += nb
            stats[th]["loops"] += float(np.sum(lp_sel))
            stats[th]["agree"] += float(np.sum(ag_sel))
            stats[th]["toks"] += nt

    out = {}
    for th in thresholds:
        st = stats[th]
        avg_r = st["loops"] / max(1.0, st["toks"])
        out[f"th={th:.2f}"] = {
            "avg_loops": round(avg_r, 3),
            "loop_savings_pct": round(100.0 * (1.0 - avg_r / 3.0), 1),
            "bpb": round(st["nll"] / (max(1.0, st["bytes"]) * math.log(2.0)), 4),
            "agree_r3_pct": round(100.0 * st["agree"] / max(1.0, st["toks"]), 1),
        }
    return out


def run_compiled_kv_benchmark(ada_model: MorphLoopAdaModel, mc_tok: Tokenizer, data_dir: Path) -> Dict[str, Any]:
    print("\n==========================================================================================================")
    print("REAL M4 MAX COMPILED STATIC RING-BUFFER KV + ADAPTIVE EARLY-EXIT BENCHMARK (512B / 4096B / 8192B)")
    print("==========================================================================================================")
    meta = json.loads((data_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])
    b0 = DenseB0MuonRef(DenseB0RefConfig(seq_len=4096))
    b0_ckpt = Path("runs/m12a_b0_20m_muon_50m/model.safetensors")
    if b0_ckpt.exists():
        b0.load_weights(str(b0_ckpt))
    mx.eval(b0.parameters())

    base_para = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. Sliding-window attention "
        "combined with a single pinned global memory bank prevents KV-cache memory from growing linearly across "
        "every layer during long-context Python and technical prose generation. "
    )
    results = {}
    print(f"  {'Context':7s} | {'Model / Mode':38s} | {'Live KV':>9s} | {'vs B0':>6s} | {'AvgR':>5s} | {'Tok/s':>7s} | {'Decode B/s':>10s}")
    print("  " + "-" * 100)
    for tag, target_b, cap in [("512 B", 256, 512), ("4096 B", 3840, 2048), ("8192 B", 7936, 4096)]:
        pr = (base_para * 40)[:target_b]
        eng = StaticMorphLoopEngine(ada_model, global_cap=cap)

        # Warmup + 2 timed runs for each mode
        _, _ = generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)
        r_b0 = [generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)[1] for _ in range(2)]

        _, _ = eng.generate_greedy(mc_tok, pr, max_new_bytes=256, exit_thresh=1.0)
        r_full = [eng.generate_greedy(mc_tok, pr, max_new_bytes=256, exit_thresh=1.0)[1] for _ in range(2)]

        _, _ = eng.generate_greedy(mc_tok, pr, max_new_bytes=256, exit_thresh=0.80)
        r_ada = [eng.generate_greedy(mc_tok, pr, max_new_bytes=256, exit_thresh=0.80)[1] for _ in range(2)]

        kv_b0 = r_b0[0]["kv_fp16_kb"]
        b0_bps = float(np.median([r["decode_bytes_per_sec"] for r in r_b0]))
        b0_tps = float(np.median([r["tokens_emitted"] / max(1e-6, r["decode_ms"] / 1000.0) for r in r_b0]))

        kv_f = r_full[0]["kv_fp16_kb"]
        f_bps = float(np.median([r["decode_bytes_per_sec"] for r in r_full]))
        f_tps = float(np.median([r["tok_per_sec"] for r in r_full]))

        a_bps = float(np.median([r["decode_bytes_per_sec"] for r in r_ada]))
        a_tps = float(np.median([r["tok_per_sec"] for r in r_ada]))
        a_avg_r = r_ada[0]["avg_loops"]
        ratio = kv_f / max(1e-6, kv_b0)

        print(f"  {tag:7s} | {'B0: Base-Fair-20M (8 Global, Eager)':38s} | {kv_b0:6.1f} KB | {'1.00x':>6s} | {'8.00':>5s} | {b0_tps:7.1f} | {b0_bps:10.1f}")
        print(f"  {tag:7s} | {'MorphLoop-Ada (Compiled Ring, R=3)':38s} | {kv_f:6.1f} KB | {ratio:5.2f}x | {'3.00':>5s} | {f_tps:7.1f} | {f_bps:10.1f}")
        print(f"  {tag:7s} | {'MorphLoop-Ada (Compiled + Exit t=0.8)':38s} | {kv_f:6.1f} KB | {ratio:5.2f}x | {a_avg_r:5.2f} | {a_tps:7.1f} | {a_bps:10.1f}")
        results[tag] = {
            "b0_kv_kb": kv_b0, "ada_kv_kb": kv_f, "kv_ratio": round(ratio, 3),
            "b0_tps": round(b0_tps, 1), "b0_bps": round(b0_bps, 1),
            "full_r3_tps": round(f_tps, 1), "full_r3_bps": round(f_bps, 1),
            "ada_080_tps": round(a_tps, 1), "ada_080_bps": round(a_bps, 1), "ada_080_avg_r": a_avg_r,
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m19_v10b_morphloop_ada_7m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=2.0e-3)
    p.add_argument("--adam-lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = MorphLoopAdaConfig()
    cache_dir = data_dir / cfg.tokenizer_tag
    tokenizer = Tokenizer.from_file(str(cache_dir / f"morphchar_{cfg.vocab_size}.json"))
    c_meta = json.loads((cache_dir / "meta.json").read_text())
    train_arr = load_token_shard(str(cache_dir / "train.u16.bin"))
    val_edu_arr = load_token_shard(str(cache_dir / "val_edu.u16.bin"))
    val_code_arr = load_token_shard(str(cache_dir / "val_code.u16.bin"))
    train_bpt = float(c_meta["train"]["bpt"])
    cfg.seq_len = int(round((2048.0 / train_bpt) / 32.0) * 32)

    vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)

    model = MorphLoopAdaModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    print("========================================================================================")
    print(f"MILESTONE 19: BReC-v10b ({cfg.name}) | Total={pc['total']/1e6:.2f}M (CharHead={pc['char_head']/1e6:.2f}M | Core4Blk={pc['core']/1e6:.2f}M | Halt={pc['halt']/1e3:.2f}K | MTP={pc['mtp']/1e6:.2f}M)")
    print(f"  Mixed Depth Training: 75% R=3 / 25% R=4 + Contiguous Anytime (R=1,R=2) + Agreement Halting")
    print("========================================================================================")

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | steps={total_steps} (warmup={warmup_steps})")

    opt, c_grad_r3, c_grad_r4, c_apply = build_morphloop_ada_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        l0, bp0, g0 = c_grad_r3(x0)
        mx.eval(l0, bp0, g0)

        x1, b1 = loader.next_batch(args.micro_batch)
        # 25% of all microbatches run R=4 (second microbatch of every even step)
        if step % 2 == 0:
            l1, bp1, g1 = c_grad_r4(x1)
        else:
            l1, bp1, g1 = c_grad_r3(x1)
        mx.eval(l1, bp1, g1)

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb_val = 0.5 * (float(bp0.item()) + float(bp1.item()))
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                max_s = 0 if step == total_steps - 1 else 64
                ve = eval_ada_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3, max_seqs=max_s)
                vc = eval_ada_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3, max_seqs=max_s)
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if step == total_steps - 1:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"alpha={rec['char_alpha']:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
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
    print("FINAL 50.33 MB FULL-SHARD EVAL + DEPTH X-RAY (R=1..4) + ADAPTIVE EARLY-EXIT PARETO + ALGO")
    print("========================================================================================")
    ve_r3 = eval_ada_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    vc_r3 = eval_ada_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    ve_r4_full = eval_ada_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=4)
    vc_r4_full = eval_ada_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=4)

    depth_edu = {f"R{r}": eval_ada_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4)}
    depth_code = {f"R{r}": eval_ada_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4)}

    scales = [round(float(v), 3) for v in model.loop_step_scale.tolist()]
    injs = [round(float(v), 3) for v in model.loop_inj_gate.tolist()]
    print(f"  Train time={total_sec/60:.1f} min | char_alpha={float(model.char_alpha.item()):.4f} | step_scales={scales} | inj_gates={injs}")
    print(f"  val_edu  (100% 4.19 MB): R=3 FULL={ve_r3['full_bpb']:.4f} | R=4 FULL={ve_r4_full['full_bpb']:.4f} | Depth64={depth_edu}")
    print(f"  val_code (100% 4.19 MB): R=3 FULL={vc_r3['full_bpb']:.4f} | R=4 FULL={vc_r4_full['full_bpb']:.4f} | Depth64={depth_code}")

    pareto_code = eval_adaptive_pareto(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_seqs=32)
    pareto_edu = eval_adaptive_pareto(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_seqs=32)
    print("\n  Adaptive Early-Exit Pareto (Code, 32 seqs):")
    for k, v in pareto_code.items():
        print(f"    {k} | avg_R={v['avg_loops']:.2f} (-{v['loop_savings_pct']:4.1f}% loops) | BPB={v['bpb']:.4f} | agree_R3={v['agree_r3_pct']:5.1f}%")
    print("  Adaptive Early-Exit Pareto (Edu, 32 seqs):")
    for k, v in pareto_edu.items():
        print(f"    {k} | avg_R={v['avg_loops']:.2f} (-{v['loop_savings_pct']:4.1f}% loops) | BPB={v['bpb']:.4f} | agree_R3={v['agree_r3_pct']:5.1f}%")

    # Test-time thinking comparison on Algo ID & OOD (R=3 vs R=4)
    model.cfg.n_loops = 3
    algo_id_r3 = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood_r3 = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    model.cfg.n_loops = 4
    algo_id_r4 = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood_r4 = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    model.cfg.n_loops = 3
    print(f"\n  Algo ID  (R=3): {algo_id_r3}")
    print(f"  Algo ID  (R=4): {algo_id_r4}")
    print(f"  Algo OOD (R=3): {algo_ood_r3}")
    print(f"  Algo OOD (R=4): {algo_ood_r4}")

    kv_bench = run_compiled_kv_benchmark(model, tokenizer, data_dir)

    print("\n====================================================================================================================")
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v10b (MorphLoop-Ada-7M) vs BReC-v9.1, BReC-v10, BReC-v8, & B0-Muon")
    print("====================================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'KV@4K':>6s} | {'FP32GB':>6s} | {'Dec@4K B/s':>10s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 116)
    print(f"  {'B0-Muon: Base-Fair-20M (8L Global)':38s} | {'19.03M':>6s} | {'1.00x':>6s} | {'4.16':>6s} | {'4,482':>10s} | {'1.2286':>8s} | {'1.6887':>7s} | {'7.0%':>6s}")
    print(f"  {'V8.1-Muon: MorphChar-v4-7M (4 Glob)':38s} | {'6.74M':>6s} | {'0.54x':>6s} | {'3.57':>6s} | {'—':>10s} | {'1.2039':>8s} | {'1.7343':>7s} | {'15.0%':>6s}")
    print(f"  {'V9.1-Muon: MorphLoop-v2-7M (Fixed R3)':38s} | {'6.66M':>6s} | {'0.24x':>6s} | {'3.82':>6s} | {'4,629':>10s} | {'1.1641':>8s} | {'1.6876':>7s} | {'12.5%':>6s}")
    print(f"  {'V10-Muon: MorphLoop-MoE-8M (Top2/8)':38s} | {'7.85M':>6s} | {'0.24x':>6s} | {'3.98':>6s} | {'3,223':>10s} | {'1.2351':>8s} | {'1.7051':>7s} | {'9.0%':>6s}")
    print(
        f"  {'V10b-Muon: MorphLoop-Ada-7M (R=3)':38s} | {pc['total']/1e6:5.2f}M | {kv_bench['4096 B']['kv_ratio']:5.2f}x | "
        f"{peak_gb:6.2f} | {kv_bench['4096 B']['full_r3_bps']:10,.0f} | {vc_r3['full_bpb']:8.4f} | {ve_r3['full_bpb']:7.4f} | "
        f"{algo_id_r3['exact_match']*100:5.1f}%"
    )
    print(
        f"  {'V10b-Muon: MorphLoop-Ada-7M (R=4)':38s} | {pc['total']/1e6:5.2f}M | {kv_bench['4096 B']['kv_ratio']:5.2f}x | "
        f"{peak_gb:6.2f} | {kv_bench['4096 B']['ada_080_bps']:10,.0f} | {vc_r4_full['full_bpb']:8.4f} | {ve_r4_full['full_bpb']:7.4f} | "
        f"{algo_id_r4['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "val_edu_r3": ve_r3,
        "val_code_r3": vc_r3,
        "val_edu_r4": ve_r4_full,
        "val_code_r4": vc_r4_full,
        "depth_scaling": {"edu64": depth_edu, "code64": depth_code},
        "pareto_code": pareto_code,
        "pareto_edu": pareto_edu,
        "algo_id_r3": algo_id_r3,
        "algo_id_r4": algo_id_r4,
        "algo_ood_r3": algo_ood_r3,
        "algo_ood_r4": algo_ood_r4,
        "kv_bench": kv_bench,
    }
    (out_dir / "summary_m19.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
