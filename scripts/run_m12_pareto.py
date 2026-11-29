"""
Milestone 12: Apples-to-Apples 50.33 MB Muon Pareto Race:
  - --model b0_muon   : Base-Fair-20M (19.03M, 16k BPE, SwiGLU) under exact same Muon + 50.33 MB cosine schedule.
  - --model mc_v4_7m  : BReC-v8.1 (MorphChar-v4-7M, 6.74M = 0.35x of B0, QK-Norm, ReLU^2, 2:1 KV, Full-Rank CharHead-8k).
Reuses already-cached shards (zero tokenizer wait), runs exact B=8x2 FP32 parity + 2-second BF16 probe.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from brec.muon import Muon
from brec.pareto_m12 import (
    DenseB0MuonRef,
    DenseB0RefConfig,
    MorphCharTinyConfig,
    MorphCharV4TinyModel,
)
from scripts.run_m8_morphchar import eval_full_shard
from scripts.run_m11_morphchar_v4 import eval_algo_clean


def load_token_shard(tok_path: str, expected_tokens: int = 0) -> np.ndarray:
    p = Path(tok_path)
    if expected_tokens > 0:
        elem_b = round(p.stat().st_size / expected_tokens)
        dtype = np.uint16 if elem_b == 2 else np.int32
    else:
        dtype = np.uint16
    return np.fromfile(str(p), dtype=dtype)


class GeneralTokenLoader:
    def __init__(self, arr: np.ndarray, tok_byte_lens_np: np.ndarray, seq_len: int, seed: int = 42):
        self.arr = arr
        self.n_total = len(arr)
        self.tok_byte_lens = tok_byte_lens_np
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> Tuple[mx.array, int]:
        offsets = self.rng.integers(0, self.n_total - self.seq_len - 1, size=batch_size)
        batch = np.stack([self.arr[p : p + self.seq_len] for p in offsets], axis=0)
        n_bytes = int(np.sum(self.tok_byte_lens[batch[:, 1:]]))
        return mx.array(batch, dtype=mx.int32), n_bytes


def _is_muon_hidden_matrix(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("tok_emb", "id_emb", "id_up", "char_emb", "char_down", "char_up", "lm_head"):
        if skip in path:
            return False
    return True


def build_muon_trainer(
    model,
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
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_hidden_matrix])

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


def probe_bf16(make_model_fn, vocab_size: int, seq_len: int, tok_byte_lens_mx: mx.array, bpt: float) -> Tuple[float, float]:
    mx.clear_cache()
    mx.reset_peak_memory()
    m = make_model_fn()
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_muon_trainer(m, tok_byte_lens_mx, 2e-3, 1.2e-3, 100, 10)
    batch = mx.random.randint(0, vocab_size, (8, seq_len), dtype=mx.int32)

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
    ram_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (5 * 16 * (seq_len - 1) * bpt) / max(1e-6, dt)
    return round(ram_gb, 2), round(bps, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, choices=["b0_muon", "mc_v4_7m"])
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, required=True)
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
    meta = json.loads((data_dir / "meta.json").read_text())

    if args.model == "b0_muon":
        cfg = DenseB0RefConfig()
        tokenizer = Tokenizer.from_file(meta["tokenizer_path"])
        train_arr = load_token_shard(meta["shards"]["train"]["tok_path"], meta["shards"]["train"]["tokens"])
        val_edu_arr = load_token_shard(meta["shards"]["val_edu"]["tok_path"], meta["shards"]["val_edu"]["tokens"])
        val_code_arr = load_token_shard(meta["shards"]["val_code"]["tok_path"], meta["shards"]["val_code"]["tokens"])
        train_bpt = float(meta["shards"]["train"]["bytes_per_token"])
        _, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=12)
        make_model = lambda: DenseB0MuonRef(cfg)
    else:
        cfg = MorphCharTinyConfig()
        cache_dir = data_dir / cfg.tokenizer_tag
        tokenizer = Tokenizer.from_file(str(cache_dir / f"morphchar_{cfg.vocab_size}.json"))
        c_meta = json.loads((cache_dir / "meta.json").read_text())
        train_arr = load_token_shard(str(cache_dir / "train.u16.bin"))
        val_edu_arr = load_token_shard(str(cache_dir / "val_edu.u16.bin"))
        val_code_arr = load_token_shard(str(cache_dir / "val_code.u16.bin"))
        train_bpt = float(c_meta["train"]["bpt"])
        cfg.seq_len = int(round((2048.0 / train_bpt) / 32.0) * 32)
        vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
        make_model = lambda: MorphCharV4TinyModel(cfg, vocab_bytes_np)

    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)
    model = make_model()
    mx.eval(model.parameters())
    pc = model.count_parameters()

    print("====================================================================================")
    print(f"MILESTONE 12 ({args.model.upper()}): {cfg.name} | Total={pc['total']/1e6:.2f}M | Breakdown={ {k: round(v/1e6, 2) for k, v in pc.items()} }")
    print(f"  vocab={cfg.vocab_size} | d={cfg.d_model} | L={cfg.n_layers} | seq_len={cfg.seq_len} (~{cfg.seq_len * train_bpt:.0f} B) | train_BPT={train_bpt:.4f}")
    print("====================================================================================")

    exact_b_per_seq = train_bpt * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = GeneralTokenLoader(train_arr, tok_byte_lens_np, cfg.seq_len, seed=args.seed)
    print(
        f"  eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 exact parity) | "
        f"target={target_bytes/1e6:.2f} MB => {total_steps} steps (warmup={warmup_steps})"
    )

    opt, c_grad, c_apply = build_muon_trainer(
        model, tok_byte_lens_mx, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    t_load_acc = 0.0
    t_grad_acc = 0.0
    t_apply_acc = 0.0
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        tl0 = time.perf_counter()
        x0, b0 = loader.next_batch(args.micro_batch)
        tl1 = time.perf_counter()
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        tg1 = time.perf_counter()

        x1, b1 = loader.next_batch(args.micro_batch)
        tl2 = time.perf_counter()
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        tg2 = time.perf_counter()

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        ta2 = time.perf_counter()

        if step > 0:
            t_load_acc += (tl1 - tl0) + (tl2 - tg1)
            t_grad_acc += (tg1 - tl1) + (tg2 - tl2)
            t_apply_acc += ta2 - tg2
        bytes_seen += b0 + b1

        if step == 20:
            print(
                f"  [PROFILE steps 1..20] loader={1000*t_load_acc/20.0:.2f}ms | "
                f"2x_c_grad={1000*t_grad_acc/20.0:.1f}ms | c_apply={1000*t_apply_acc/20.0:.1f}ms"
            )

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
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                if step == total_steps - 1:
                    ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
                    vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_edu_64"] = ve["bpb_64_seqs"]
                    rec["val_code_full"] = vc["full_bpb"]
                    rec["val_code_64"] = vc["bpb_64_seqs"]
                else:
                    ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=64)
                    vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=64)
                    rec["val_edu_64"] = ve["full_bpb"]
                    rec["val_code_64"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n====================================================================================")
    print(f"FINAL FULL-SHARD 4.19 MB EVAL ({cfg.name}) + ALGO + DEMOS + BF16 PROBE")
    print("====================================================================================")
    ve_final = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    vc_final = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)

    xray = {}
    if args.model == "mc_v4_7m":
        ve_zc = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
        vc_zc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
        ve_ze = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
        vc_ze = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
        xray = {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        }
        print(f"  Learned char_alpha={xray['char_alpha']:.4f} | Edu 0_CHAR={xray['edu_0_char']:.4f} 0_EID={xray['edu_0_eid']:.4f} | Code 0_CHAR={xray['code_0_char']:.4f} 0_EID={xray['code_0_eid']:.4f}")

    print(f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} | exact_BPT={ve_final['exact_bpt']:.3f}")
    print(f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} | exact_BPT={vc_final['exact_bpt']:.3f}")

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that"),
        ("english_2", "In modern computer architecture, memory bandwidth"),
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

    bf16_gb, bf16_bps = probe_bf16(make_model, cfg.vocab_size, cfg.seq_len, tok_byte_lens_mx, train_bpt)
    print(f"\n  BF16 Probe (B=8x2, MUON): Peak RAM = {bf16_gb:.2f} GB | Speed = {bf16_bps:,.0f} B/s")

    act_per_byte = ((pc["core"] + cfg.vocab_size * cfg.d_model) / max(1.0, train_bpt)) / 1e6
    kv_banks = cfg.n_layers if args.model == "b0_muon" else sum(1 for l in model.layers if not l.is_shared_kv)
    d_head = cfg.d_model // cfg.n_heads
    kv_ratio_vs_b0 = (kv_banks * cfg.n_kv_heads * d_head / train_bpt) / (8.0 * 2.0 * 64.0 / 3.0546)

    print("\n====================================================================================")
    print(f"50.3 MB MUON PARETO SCORECARD: {cfg.name}")
    print("====================================================================================")
    print(f"  {'Model @ 50.3 MB Exact Byte Parity':36s} | {'Params':>6s} | {'Act/B':>5s} | {'KV':>5s} | {'FP32GB':>6s} | {'BF16GB':>6s} | {'Speed B/s':>10s} | {'CodeFull':>8s} | {'EduFull':>7s} | {'AlgoID':>6s}")
    print("  " + "-" * 124)
    print(f"  {'B0: Base-Fair-20M (AdamW, mid-250M)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'1.00x':>5s} | {'3.99':>6s} | {'2.00':>6s} | {'110,538':>10s} | {'(64:1.51)':>8s} | {'(1.80)':>7s} | {'(250M:23%)':>6s}")
    print(f"  {'V8: MorphChar-v4-12M (MUON)':36s} | {'12.57M':>6s} | {'4.99M':>5s} | {'0.55x':>5s} | {'4.23':>6s} | {'2.36':>6s} | {'123,079':>10s} | {'1.1368':>8s} | {'1.6688':>7s} | {'16.0%':>6s}")
    print(
        f"  {cfg.name:36s} | {pc['total']/1e6:5.2f}M | {act_per_byte:4.2f}M | {kv_ratio_vs_b0:4.2f}x | "
        f"{peak_gb:6.2f} | {bf16_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['full_bpb']:8.4f} | "
        f"{ve_final['full_bpb']:7.4f} | {algo_id['exact_match']*100:5.1f}%"
    )

    summary = {
        "model": args.model,
        "config": cfg.__dict__,
        "params": pc,
        "act_m_per_byte": round(act_per_byte, 3),
        "kv_ratio_vs_b0": round(kv_ratio_vs_b0, 3),
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "peak_gb_bf16": bf16_gb,
        "speed_bf16_bps": bf16_bps,
        "val_edu": ve_final,
        "val_code": vc_final,
        "xray": xray,
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
    }
    (out_dir / "summary_m12.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
