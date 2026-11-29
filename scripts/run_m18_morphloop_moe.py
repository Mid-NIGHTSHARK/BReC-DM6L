"""
Milestone 18: BReC-v10 (MorphLoop-MoE-8M, 7.85M Total | 6.51M Active Core/Tok | Top-2/8 ReLU^2 Experts)
Controlled 50.33 MB Muon Race on M4 Max!
  - Exact 50.33 MB Muon parity vs B0-Muon (19.03M), MorphChar-v4-12M (12.57M), MorphChar-v4-7M (6.74M),
    and MorphLoop-v2-7M (6.66M).
  - Full 4.19 MB exact-byte eval + Routing X-Ray (expert balance, cross-loop expert switch rate!) +
    Depth X-Ray (R=1..3) + 200 ID / 200 OOD Algo EM + Demos + BF16 Probe + 512B/4KB Live KV Benchmark.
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
from brec.morphloop_moe import (
    MorphLoopMoEConfig,
    MorphLoopMoEModel,
    generate_morphloop_moe_kv_cached,
)
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard


def _is_muon_moe_matrix(path: str, param: mx.array) -> bool:
    """Routes all 2D attention & individual 2D expert matrices to Muon; routers/embs stay on AdamW."""
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "loop_emb", "router", "lm_head"):
        if skip in path:
            return False
    return True


def build_morphloop_moe_trainer(
    model: MorphLoopMoEModel,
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
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_moe_matrix])

    def loss_fn(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = nn.value_and_grad(model, loss_fn)

    def micro_grad_fn(x: mx.array):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def eval_moe_shard(
    model: MorphLoopMoEModel,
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
            x, tok_byte_lens_mx, include_mtp=False, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid,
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


def eval_routing_xray(model: MorphLoopMoEModel, tok_arr: np.ndarray, seq_len: int, n_seqs: int = 32) -> Dict[str, Any]:
    """Measures expert load balance and cross-loop expert specialization (Loop 1 vs Loop 2 vs Loop 3)."""
    E = model.cfg.n_experts
    windows = tok_arr[: n_seqs * seq_len].reshape(n_seqs, seq_len)
    loc_counts = np.zeros(E, dtype=np.int64)
    glb_counts = np.zeros(E, dtype=np.int64)
    loc_switch_12, loc_switch_23, loc_total = 0, 0, 0
    glb_switch_12, glb_switch_23, glb_total = 0, 0, 0

    for bi in range(0, n_seqs, 8):
        x = mx.array(windows[bi : bi + 8], dtype=mx.int32)
        _, _, _, _, l_inds, g_inds = model.forward_with_aux(x, collect_inds=True)
        mx.eval(*l_inds, *g_inds)
        ln = [np.sort(np.asarray(t), axis=-1) for t in l_inds]
        gn = [np.sort(np.asarray(t), axis=-1) for t in g_inds]
        for arr in ln:
            loc_counts += np.bincount(arr.reshape(-1), minlength=E)
        for arr in gn:
            glb_counts += np.bincount(arr.reshape(-1), minlength=E)
        if len(ln) >= 3:
            loc_switch_12 += int(np.sum(np.any(ln[0] != ln[1], axis=-1)))
            loc_switch_23 += int(np.sum(np.any(ln[1] != ln[2], axis=-1)))
            loc_total += ln[0].shape[0] * ln[0].shape[1]
            glb_switch_12 += int(np.sum(np.any(gn[0] != gn[1], axis=-1)))
            glb_switch_23 += int(np.sum(np.any(gn[1] != gn[2], axis=-1)))
            glb_total += gn[0].shape[0] * gn[0].shape[1]

    def _stats(c, s12, s23, tot):
        p = c / max(1, c.sum())
        ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12))) / math.log(E))
        return {
            "load_pct": [round(100.0 * float(v), 1) for v in p],
            "min_pct": round(100.0 * float(p.min()), 1),
            "max_pct": round(100.0 * float(p.max()), 1),
            "norm_entropy": round(ent, 4),
            "switch_r1_r2_pct": round(100.0 * s12 / max(1, tot), 1),
            "switch_r2_r3_pct": round(100.0 * s23 / max(1, tot), 1),
        }

    return {
        "loop_local": _stats(loc_counts, loc_switch_12, loc_switch_23, loc_total),
        "loop_global": _stats(glb_counts, glb_switch_12, glb_switch_23, glb_total),
    }


def probe_bf16_moe(cfg: MorphLoopMoEConfig, vb: np.ndarray, tok_byte_lens_mx: mx.array, bpt: float) -> Tuple[float, float]:
    mx.clear_cache()
    mx.reset_peak_memory()
    m = MorphLoopMoEModel(cfg, vb)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_morphloop_moe_trainer(m, tok_byte_lens_mx, 2.0e-3, 1.2e-3, 100, 10)
    batch = mx.random.randint(0, cfg.vocab_size, (8, cfg.seq_len), dtype=mx.int32)

    l0, bp0, g0 = c_grad(batch)
    mx.eval(l0, bp0, g0)
    l1, bp1, g1 = c_grad(batch)
    mx.eval(l1, bp1, g1)
    gn, lr = c_apply(g0, g1)
    mx.eval(m.state, opt.state, gn, lr)

    t0 = time.perf_counter()
    for _ in range(5):
        l0, bp0, g0 = c_grad(batch)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(batch)
        mx.eval(l1, bp1, g1)
        gn, lr = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr)
    dt = time.perf_counter() - t0
    return round(mx.get_peak_memory() / (1024 ** 3), 2), round((5 * 16 * (cfg.seq_len - 1) * bpt) / max(1e-6, dt), 0)


def run_multi_context_kv_moe(moe_model: MorphLoopMoEModel, mc_tok: Tokenizer, data_dir: Path) -> Dict[str, Any]:
    print("\n========================================================================================")
    print("REAL M4 MAX MULTI-CONTEXT KV-CACHE BENCHMARK: MorphLoop-MoE-8M vs B0-20M (512B & 4096B)")
    print("========================================================================================")
    meta = json.loads((data_dir / "meta.json").read_text())
    b0_tok = Tokenizer.from_file(meta["tokenizer_path"])
    b0 = DenseB0MuonRef(DenseB0RefConfig(seq_len=2048))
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
    print(f"  {'Context':8s} | {'Model':36s} | {'Live KV (FP16)':>14s} | {'Ratio vs B0':>11s} | {'Prefill':>8s} | {'Decode B/s':>10s}")
    print("  " + "-" * 100)
    for tag, target_b in [("512 B", 256), ("4096 B", 3840)]:
        pr = (base_para * 20)[:target_b]
        _, _ = generate_morphloop_moe_kv_cached(moe_model, mc_tok, pr, max_new_bytes=256)
        r_ml = [generate_morphloop_moe_kv_cached(moe_model, mc_tok, pr, max_new_bytes=256)[1] for _ in range(2)]
        _, _ = generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)
        r_b0 = [generate_greedy_kv_cached(b0, b0_tok, pr, max_new_bytes=256)[1] for _ in range(2)]

        kv_ml = r_ml[0]["kv_fp16_kb"]
        kv_b0 = r_b0[0]["kv_fp16_kb"]
        bps_ml = float(np.median([r["decode_bytes_per_sec"] for r in r_ml]))
        bps_b0 = float(np.median([r["decode_bytes_per_sec"] for r in r_b0]))
        ratio = kv_ml / max(1e-6, kv_b0)
        print(f"  {tag:8s} | {'B0: Base-Fair-20M (8 Global)':36s} | {kv_b0:11.1f} KB | {'1.00x':>11s} | {r_b0[0]['prefill_ms']:6.1f}ms | {bps_b0:10.1f}")
        print(f"  {tag:8s} | {'BReC-v10: MorphLoop-MoE-8M (Top2/8)':36s} | {kv_ml:11.1f} KB | {ratio:10.2f}x | {r_ml[0]['prefill_ms']:6.1f}ms | {bps_ml:10.1f}")
        results[tag] = {"b0_kv_kb": kv_b0, "ml_kv_kb": kv_ml, "kv_ratio": round(ratio, 3), "b0_bps": round(bps_b0, 1), "ml_bps": round(bps_ml, 1)}
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m18_v10_morphloop_moe_8m_50m")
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

    cfg = MorphLoopMoEConfig()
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

    model = MorphLoopMoEModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    print("========================================================================================")
    print(f"MILESTONE 18: BReC-v10 ({cfg.name}) | Total={pc['total']/1e6:.2f}M | ActiveCore/Tok={pc['active_core_per_tok']/1e6:.2f}M (vs v9.1 9.26M, B0 12.59M)")
    print(f"  CharHead={pc['char_head']/1e6:.2f}M | CoreMoE={pc['core']/1e6:.2f}M (Top-{cfg.top_k}/{cfg.n_experts} d_exp={cfg.d_expert}) | MTP={pc['mtp']/1e6:.2f}M | R={cfg.n_loops} | 1 Global KV")
    print("========================================================================================")

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | steps={total_steps} (warmup={warmup_steps})")

    opt, c_grad, c_apply = build_morphloop_moe_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    t_grad_acc = 0.0
    t_apply_acc = 0.0
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        x0, b0 = loader.next_batch(args.micro_batch)
        tg0 = time.perf_counter()
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        tg1 = time.perf_counter()

        x1, b1 = loader.next_batch(args.micro_batch)
        tg2 = time.perf_counter()
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        tg3 = time.perf_counter()

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        ta1 = time.perf_counter()

        if step > 0:
            t_grad_acc += (tg1 - tg0) + (tg3 - tg2)
            t_apply_acc += ta1 - tg3
        bytes_seen += b0 + b1

        if step == 20:
            print(f"  [PROFILE steps 1..20] 2x_c_grad={1000*t_grad_acc/20.0:.1f}ms | c_apply={1000*t_apply_acc/20.0:.1f}ms")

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
                ve = eval_moe_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                vc = eval_moe_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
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
    print("FINAL 50.33 MB FULL-SHARD EVAL + ROUTING X-RAY + DEPTH X-RAY (R=1..3) + ALGO + DEMOS")
    print("========================================================================================")
    ve_final = eval_moe_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len)
    vc_final = eval_moe_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len)
    vc_zc = eval_moe_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, zero_char=True, max_seqs=64)
    vc_r1 = eval_moe_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=1, max_seqs=64)
    vc_r2 = eval_moe_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=2, max_seqs=64)
    ve_r1 = eval_moe_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=1, max_seqs=64)
    ve_r2 = eval_moe_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=2, max_seqs=64)

    routing_code = eval_routing_xray(model, val_code_arr, cfg.seq_len, n_seqs=32)
    routing_edu = eval_routing_xray(model, val_edu_arr, cfg.seq_len, n_seqs=32)

    scales = [round(float(v), 3) for v in model.loop_step_scale.tolist()]
    injs = [round(float(v), 3) for v in model.loop_inj_gate.tolist()]
    print(f"  Train time={total_sec/60:.1f} min | char_alpha={float(model.char_alpha.item()):.4f} | step_scales={scales} | inj_gates={injs}")
    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | R=1:{ve_r1['full_bpb']:.4f} -> R=2:{ve_r2['full_bpb']:.4f} -> R=3:{ve_final['bpb_64_seqs']:.4f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | R=1:{vc_r1['full_bpb']:.4f} -> R=2:{vc_r2['full_bpb']:.4f} -> R=3:{vc_final['bpb_64_seqs']:.4f}")
    print(f"  Routing Code (Local) : loads={routing_code['loop_local']['load_pct']} | ent={routing_code['loop_local']['norm_entropy']} | switch R1->R2={routing_code['loop_local']['switch_r1_r2_pct']}% R2->R3={routing_code['loop_local']['switch_r2_r3_pct']}%")
    print(f"  Routing Code (Global): loads={routing_code['loop_global']['load_pct']} | ent={routing_code['loop_global']['norm_entropy']} | switch R1->R2={routing_code['loop_global']['switch_r1_r2_pct']}% R2->R3={routing_code['loop_global']['switch_r2_r3_pct']}%")
    print(f"  Routing Edu  (Local) : loads={routing_edu['loop_local']['load_pct']} | ent={routing_edu['loop_local']['norm_entropy']} | switch R1->R2={routing_edu['loop_local']['switch_r1_r2_pct']}% R2->R3={routing_edu['loop_local']['switch_r2_r3_pct']}%")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that"),
        ("python", "def fibonacci(n):\n    if"),
        ("python_2", "def binary_search(arr, target):\n    left, right ="),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + 1-Pass Lossless Speculative B/pass:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, _ = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.7, top_p=0.9, use_speculative=False)
        _, spec_st = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.0, use_speculative=True)
        demos[tag] = {"text": txt, "spec_stats": spec_st}
        print(f"    [{tag:9s} | spec={spec_st['bytes_per_pass']:.2f} B/pass]: {txt.replace(chr(10), '\\n')}")

    bf16_gb, bf16_bps = probe_bf16_moe(cfg, vocab_bytes_np, tok_byte_lens_mx, train_bpt)
    print(f"\n  BF16 Probe (B=8x2, MUON): Peak RAM = {bf16_gb:.2f} GB | Speed = {bf16_bps:,.0f} B/s")

    kv_bench = run_multi_context_kv_moe(model, tokenizer, data_dir)

    print("\n===============================================================================================================")
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v10 (MorphLoop-MoE-8M) vs BReC-v9.1, BReC-v8, & B0-Muon")
    print("===============================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'ActCor':>6s} | {'KV@4K':>6s} | {'FP32GB':>6s} | {'Speed B/s':>10s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 124)
    print(f"  {'B0-Muon: Base-Fair-20M (8L Global)':38s} | {'19.03M':>6s} | {'12.59M':>6s} | {'1.00x':>6s} | {'4.16':>6s} | {'115,341':>10s} | {'1.2286':>8s} | {'1.6887':>7s} | {'7.0%':>6s}")
    print(f"  {'V8-Muon: MorphChar-v4-12M (8L,4Glob)':38s} | {'12.57M':>6s} | {'10.03M':>6s} | {'0.55x':>6s} | {'4.23':>6s} | {'123,079':>10s} | {'1.1368':>8s} | {'1.6688':>7s} | {'16.0%':>6s}")
    print(f"  {'V8.1-Muon: MorphChar-v4-7M (8L,4Glob)':38s} | {'6.74M':>6s} | {'5.52M':>6s} | {'0.54x':>6s} | {'3.57':>6s} | {'201,628':>10s} | {'1.2039':>8s} | {'1.7343':>7s} | {'15.0%':>6s}")
    print(f"  {'V9.1-Muon: MorphLoop-v2-7M (Dense R3)':38s} | {'6.66M':>6s} | {'9.26M':>6s} | {'0.24x':>6s} | {'3.82':>6s} | {'128,638':>10s} | {'1.1641':>8s} | {'1.6876':>7s} | {'12.5%':>6s}")
    print(
        f"  {'V10-Muon: MorphLoop-MoE-8M (Top2/8)':38s} | {pc['total']/1e6:5.2f}M | {pc['active_core_per_tok']/1e6:5.2f}M | "
        f"{kv_bench['4096 B']['kv_ratio']:5.2f}x | {peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['full_bpb']:8.4f} | "
        f"{ve_final['full_bpb']:7.4f} | {algo_id['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "peak_gb_bf16": bf16_gb,
        "speed_bf16_bps": bf16_bps,
        "val_edu": ve_final,
        "val_code": vc_final,
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "step_scales": scales,
            "inj_gates": injs,
            "code_0_char": vc_zc["full_bpb"],
            "code_r1": vc_r1["full_bpb"],
            "code_r2": vc_r2["full_bpb"],
            "edu_r1": ve_r1["full_bpb"],
            "edu_r2": ve_r2["full_bpb"],
            "routing_code": routing_code,
            "routing_edu": routing_edu,
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
        "kv_bench": kv_bench,
    }
    (out_dir / "summary_m18.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
