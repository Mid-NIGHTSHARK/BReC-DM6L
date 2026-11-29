"""
Milestone 21: BReC-v11a (MorphLoop-NoPE-7M, 6.81M Params) Controlled 50.33 MB Muon Race on M4 Max!
  - Tests 3 surgical upgrades over M20A (MorphLoop-Ada-v2-7M):
      1. SWA-RoPE + Depth-2 Global-NoPE (0 RoPE on Global KV -> clean 4KB/8KB extrapolation!).
      2. Step-Invariant Contractive PARCAE Adapter (0 step-indexed loop_emb[r] -> stable R=4..6!).
      3. Exact mx.checkpoint on the recurrent loop body (slashes FP32 training RAM below B0!).
  - Includes REAL Long-Context Quality Eval (held-out val_code & val_edu BPB at 2KB / 4KB / 8KB!)
    directly comparing BReC-v11a (Global-NoPE) vs saved M20A (Global-RoPE)!
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_ada_v2 import MorphLoopAdaV2Config, MorphLoopAdaV2Model
from brec.morphloop_v11a import (
    MorphLoopV11aConfig,
    MorphLoopV11aModel,
    StaticMorphLoopV11aEngine,
)
from brec.muon import Muon
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard


def _is_muon_v11a_matrix(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "lm_head"):
        if skip in path:
            return False
    return True


def build_v11a_trainer(
    model: MorphLoopV11aModel,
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
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_v11a_matrix])

    def loss_fn(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True, use_checkpoint=m.cfg.use_checkpoint)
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


def eval_v11a_shard(
    model,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    n_loops_override: Optional[int] = None,
    zero_char: bool = False,
    max_seqs: int = 0,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    n_batches = max(1, n_seq // batch_size)
    if n_seq < batch_size:
        batch_size = max(1, n_seq)
        n_batches = 1

    cum_nll = 0.0
    cum_bytes = 0.0
    bpb_64 = None
    for bi in range(n_batches):
        x = mx.array(windows[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        kwargs = dict(include_mtp=False, n_loops_override=n_loops_override, zero_char=zero_char)
        if isinstance(model, MorphLoopV11aModel):
            kwargs["use_checkpoint"] = False
        _, bpb, nb = model.compute_loss(x, tok_byte_lens_mx, **kwargs)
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


def eval_long_context_extrapolation(
    v11a_model: MorphLoopV11aModel,
    val_code_arr: np.ndarray,
    val_edu_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    vocab_bytes_np: np.ndarray,
    base_seq_len: int,
) -> Dict[str, Any]:
    """TRUE Long-Context BPB Extrapolation Test: 2KB (1x), 4KB (2x), 8KB (4x) — Global-NoPE vs Global-RoPE!"""
    print("\n========================================================================================")
    print("TRUE LONG-CONTEXT EXTRAPOLATION TEST (Held-Out BPB @ 2KB / 4KB / 8KB — NoPE vs RoPE)")
    print("========================================================================================")
    models = [("BReC-v11a (Global-NoPE)", v11a_model)]
    m20a_ckpt = Path("runs/m20a_v101_morphloop_ada_v2_7m_50m/model.safetensors")
    if m20a_ckpt.exists():
        m20a = MorphLoopAdaV2Model(MorphLoopAdaV2Config(seq_len=base_seq_len), vocab_bytes_np)
        m20a.load_weights(str(m20a_ckpt))
        mx.eval(m20a.parameters())
        models.insert(0, ("BReC-v10.1 (Global-RoPE, M20A)", m20a))

    results = {}
    print(f"  {'Model @ 50.33 MB':32s} | {'Code 2K':>8s} | {'Code 4K':>8s} | {'Code 8K':>8s} | {'Edu 2K':>8s} | {'Edu 4K':>8s} | {'Edu 8K':>8s}")
    print("  " + "-" * 94)
    for name, mdl in models:
        row = {}
        for label, mult, bs, n_s in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
            L = base_seq_len * mult
            rc = eval_v11a_shard(mdl, val_code_arr, tok_byte_lens_mx, L, batch_size=bs, max_seqs=n_s)["full_bpb"]
            re = eval_v11a_shard(mdl, val_edu_arr, tok_byte_lens_mx, L, batch_size=bs, max_seqs=n_s)["full_bpb"]
            row[f"code_{label}"] = rc
            row[f"edu_{label}"] = re
        results[name] = row
        print(
            f"  {name:32s} | {row['code_2K']:8.4f} | {row['code_4K']:8.4f} | {row['code_8K']:8.4f} | "
            f"{row['edu_2K']:8.4f} | {row['edu_4K']:8.4f} | {row['edu_8K']:8.4f}"
        )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m21_v11a_morphloop_nope_7m_50m")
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

    cfg = MorphLoopV11aConfig()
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

    model = MorphLoopV11aModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)

    print("========================================================================================")
    print(f"MILESTONE 21: BReC-v11a ({cfg.name}) @ {args.train_mb:.2f} MB | Total={pc['total']/1e6:.2f}M (PARCAE={pc['parcae']/1e3:.1f}K)")
    print(f"  SWA-RoPE + Depth-2 Global-NoPE + Step-Invariant Contractive PARCAE + mx.checkpoint={cfg.use_checkpoint}")
    print(f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 FP32 parity) | steps={total_steps}")
    print("========================================================================================")

    opt, c_grad, c_apply = build_v11a_trainer(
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
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)

        x1, b1 = loader.next_batch(args.micro_batch)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        bytes_seen += b0 + b1

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb_val = 0.5 * (float(bp0.item()) + float(bp1.item()))
            mean_dec = float(mx.mean(mx.sigmoid(model.rec.decay_logit)).item())
            mean_dt = float(mx.mean(mx.sigmoid(model.rec.dt_logit)).item())
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "decay": round(mean_dec, 3),
                "dt": round(mean_dt, 3),
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                max_s = 0 if step == total_steps - 1 else 64
                ve = eval_v11a_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                vc = eval_v11a_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, max_seqs=max_s)
                rec["val_edu_64"] = ve["bpb_64_seqs"]
                rec["val_code_64"] = vc["bpb_64_seqs"]
                if step == total_steps - 1:
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_code_full"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"decay={mean_dec:.3f} dt={mean_dt:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | decay={mean_dec:.3f} dt={mean_dt:.3f} | "
                    f"gnorm={rec['grad_norm']:.3f} | RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n========================================================================================")
    print("FINAL 50.33 MB EVAL + STEP-INVARIANT DEPTH EXTRAPOLATION (R=1..6) + ALGO")
    print("========================================================================================")
    ve_r3 = eval_v11a_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    vc_r3 = eval_v11a_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=3)
    depth_edu = {f"R{r}": eval_v11a_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4, 5, 6)}
    depth_code = {f"R{r}": eval_v11a_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, n_loops_override=r, max_seqs=64)["full_bpb"] for r in (1, 2, 3, 4, 5, 6)}

    print(f"  Train time={total_sec/60:.1f} min | Peak FP32 RAM={peak_gb:.2f} GB (vs v10.1 4.01 GB, B0 4.16 GB) | step_scale={float(model.rec.step_scale.item()):.3f}")
    print(f"  val_edu  (100% 4.19 MB): R=3 FULL={ve_r3['full_bpb']:.4f} | Depth R=1..6={depth_edu}")
    print(f"  val_code (100% 4.19 MB): R=3 FULL={vc_r3['full_bpb']:.4f} | Depth R=1..6={depth_code}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples, R=3): {algo_id}")
    print(f"  Algo OOD (200 samples, R=3): {algo_ood}")

    lc_res = eval_long_context_extrapolation(model, val_code_arr, val_edu_arr, tok_byte_lens_mx, vocab_bytes_np, cfg.seq_len)

    # Quick 8 KB compiled speed & KV check
    base_para = (
        "In modern computer architecture, memory bandwidth and cache locality determine the real-world "
        "speed of neural network inference on unified-memory Apple Silicon systems. Sliding-window attention "
        "combined with a single pinned global memory bank prevents KV-cache memory from growing linearly across "
        "every layer during long-context Python and technical prose generation. "
    )
    eng = StaticMorphLoopV11aEngine(model, global_cap=4096)
    _ = eng.generate_fixed_tokens(tokenizer, (base_para * 40)[:7936], n_tokens=64)
    st_8k = eng.generate_fixed_tokens(tokenizer, (base_para * 40)[:7936], n_tokens=256)
    print(f"\n  Compiled Static Ring + Global-NoPE @ 8 KB: KV={st_8k['kv_fp16_kb']:.1f} KB | Tok/s={st_8k['tok_per_sec']} | Decode B/s={st_8k['decode_bytes_per_sec']}")

    print("\n====================================================================================================================")
    print("50.33 MB CONTROLLED MUON SCORECARD: BReC-v11a (NoPE + PARCAE + Ckpt) vs BReC-v10.1, BReC-v9.1, & B0-Muon")
    print("====================================================================================================================")
    print(f"  {'Model @ 50.33 MB (ALL IDENTICAL MUON)':38s} | {'Params':>6s} | {'FP32GB':>6s} | {'Speed B/s':>10s} | {'Code2K':>7s} | {'Code8K':>7s} | {'Edu2K':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 114)
    print(f"  {'B0-Muon: Base-Fair-20M (8L Global)':38s} | {'19.03M':>6s} | {'4.16':>6s} | {'115,341':>10s} | {'1.2286':>7s} | {'—':>7s} | {'1.6887':>7s} | {'7.0%':>6s}")
    m20_c8 = lc_res.get("BReC-v10.1 (Global-RoPE, M20A)", {}).get("code_8K", 0.0)
    print(f"  {'V10.1-Muon: MorphLoop-Ada-v2 (RoPE)':38s} | {'6.66M':>6s} | {'4.01':>6s} | {'116,056':>10s} | {'1.1257':>7s} | {m20_c8:7.4f} | {'1.6758':>7s} | {'14.0%':>6s}")
    v11_c8 = lc_res["BReC-v11a (Global-NoPE)"]["code_8K"]
    print(
        f"  {'V11a-Muon: MorphLoop-NoPE+PARCAE':38s} | {pc['total']/1e6:5.2f}M | {peak_gb:6.2f} | {avg_bps:10,.0f} | "
        f"{vc_r3['full_bpb']:7.4f} | {v11_c8:7.4f} | {ve_r3['full_bpb']:7.4f} | {algo_id['exact_match']*100:5.1f}%"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "val_edu_r3": ve_r3,
        "val_code_r3": vc_r3,
        "depth_r1_to_r6": {"edu64": depth_edu, "code64": depth_code},
        "long_context": lc_res,
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "kv_8k": st_8k,
    }
    (out_dir / "summary_m21.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
