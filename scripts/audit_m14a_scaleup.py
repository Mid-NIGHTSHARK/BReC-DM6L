"""
Stage 14A: 45-Second Pre-Flight Hardware, Precision, & Data-Builder Audit for MorphChar-v4-27M.
  1. Checks Apple Silicon unified RAM, existing data/ directories, and dataset builder scripts.
  2. Benchmarks MorphChar-v4-27M (27.00M: d=512, 10L, 8Q/2KV, ReLU2=1792, 2:1 KV, Full-Rank CharHead-8k)
     across FP32 vs BF16 and B=8x2 vs B=16x1 (separating grad time vs Muon apply time).
"""
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.muon import Muon
from brec.pareto_m12 import MorphCharTinyConfig, MorphCharV4TinyModel
from scripts.run_m12_pareto import _is_muon_hidden_matrix, build_muon_trainer


def _get_system_ram_gb() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
        return f"{int(out) / (1024 ** 3):.0f} GB"
    except Exception:
        return "unknown"


def _bench_config(label: str, cfg: MorphCharTinyConfig, use_bf16: bool, micro_batch: int, accum: int, steps: int = 6):
    mx.clear_cache()
    mx.reset_peak_memory()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    lens_mx = mx.full((cfg.vocab_size,), 3, dtype=mx.int32)

    m = MorphCharV4TinyModel(cfg, vb)
    if use_bf16:
        m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    params_m = m.count_parameters()["total"] / 1e6

    if accum == 2:
        opt, c_grad, c_apply = build_muon_trainer(m, lens_mx, peak_lr=2.0e-3, adam_lr=1.2e-3, total_steps=100, warmup_steps=10)
        batch = mx.random.randint(0, cfg.vocab_size, (micro_batch, cfg.seq_len), dtype=mx.int32)

        # Warmup compile
        l0, bp0, g0 = c_grad(batch)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(batch)
        mx.eval(l1, bp1, g1)
        gn, lr = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr)

        t_grad = 0.0
        t_app = 0.0
        for _ in range(steps):
            t0 = time.perf_counter()
            l0, bp0, g0 = c_grad(batch)
            mx.eval(l0, bp0, g0)
            l1, bp1, g1 = c_grad(batch)
            mx.eval(l1, bp1, g1)
            t1 = time.perf_counter()
            gn, lr = c_apply(g0, g1)
            mx.eval(m.state, opt.state, gn, lr)
            t2 = time.perf_counter()
            t_grad += t1 - t0
            t_app += t2 - t1
        dt = t_grad + t_app
        eff_b = micro_batch * 2
    else:
        muon_sched = optim.cosine_decay(2.0e-3, 100, 2.0e-4)
        adam_sched = optim.cosine_decay(1.2e-3, 100, 1.2e-4)
        opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.08, nesterov=True, ns_steps=5)
        opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
        opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_hidden_matrix])

        def loss_fn(model, x):
            loss, bpb, _ = model.compute_loss(x, lens_mx, include_mtp=True)
            return loss, bpb

        vg = nn.value_and_grad(m, loss_fn)
        state = [m.state, opt.state]

        def step_fn(x):
            (loss, bpb), grads = vg(m, x)
            grads, gnorm = optim.clip_grad_norm(grads, 1.0)
            opt.update(m, grads)
            return loss, bpb, gnorm

        c_step = mx.compile(step_fn, inputs=state, outputs=state)
        batch = mx.random.randint(0, cfg.vocab_size, (micro_batch, cfg.seq_len), dtype=mx.int32)
        out = c_step(batch)
        mx.eval(m.state, opt.state, *out)

        t0 = time.perf_counter()
        for _ in range(steps):
            out = c_step(batch)
            mx.eval(m.state, opt.state, *out)
        dt = time.perf_counter() - t0
        t_grad = dt
        t_app = 0.0
        eff_b = micro_batch

    ram_gb = mx.get_peak_memory() / (1024 ** 3)
    bpt = 2.7610
    bps = (steps * eff_b * (cfg.seq_len - 1) * bpt) / max(1e-6, dt)
    print(
        f"  {label:46s} | {params_m:5.2f}M | {ram_gb:5.2f} GB | "
        f"{1000*t_grad/steps:6.1f}ms grad | {1000*t_app/steps:5.1f}ms opt | {bps:9,.0f} B/s"
    )


def main():
    print("========================================================================================")
    print("1. MACHINE & EXISTING DATA / BUILDER SCRIPT INVENTORY")
    print("========================================================================================")
    print(f"  System Unified RAM : {_get_system_ram_gb()}")
    print(f"  MLX Metal Device   : {mx.default_device()}")

    data_root = Path("data")
    if data_root.exists():
        print("\n  data/ contents:")
        for p in sorted(data_root.rglob("*")):
            if p.is_file() and p.stat().st_size >= 1024 * 1024:
                print(f"    {str(p):48s} | {p.stat().st_size / (1024**2):7.1f} MiB")
            elif p.name == "meta.json":
                print(f"    {str(p):48s} | meta.json")

    meta_250 = Path("data/mix_250mb/meta.json")
    if meta_250.exists():
        print("\n  data/mix_250mb/meta.json:")
        print(json.dumps(json.loads(meta_250.read_text()), indent=2))

    print("\n  Data-related scripts in scripts/:")
    for sp in sorted(Path("scripts").glob("*.py")):
        if any(k in sp.name.lower() for k in ("data", "mix", "build", "prep", "download", "gen")):
            print(f"    {sp}")

    print("\n========================================================================================")
    print("2. MORPHCHAR-V4-27M (d=512, 10L, 8Q/2KV, 2:1KV, ReLU2=1792) FP32 vs BF16 BENCHMARK")
    print("========================================================================================")
    cfg_27m = MorphCharTinyConfig(
        name="morphchar-v4-27m",
        vocab_size=8192,
        max_token_bytes=12,
        d_char=24,
        char_hidden=256,   # 256 + 256 = 512 => 100% FULL RANK!
        id_rank=256,
        d_model=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,      # d_head = 64
        d_ffn=1792,        # 2-matrix ReLU^2 MLP
        kv_share_every=2,  # 5 KV banks across 10 layers
        use_qk_norm=True,
        seq_len=736,       # ~2,032 B context
        mtp_heads=1,
    )
    m_tmp = MorphCharV4TinyModel(cfg_27m, np.zeros((8192, 12), dtype=np.int32))
    pc = m_tmp.count_parameters()
    print(f"  Breakdown: total={pc['total']/1e6:.2f}M | char_head={pc['char_head']/1e6:.2f}M | core10L={pc['core']/1e6:.2f}M | mtp1={pc['mtp']/1e6:.2f}M")
    print(f"  {'Benchmark Configuration (L=736, ~2KB/seq)':46s} | {'Params':>6s} | {'Peak RAM':>8s} | {'Grad/step':>11s} | {'Opt/step':>9s} | {'Throughput':>13s}")
    print("  " + "-" * 108)

    _bench_config("27M FP32  B=8x2  (eff=32 KB/step)", cfg_27m, use_bf16=False, micro_batch=8, accum=2)
    _bench_config("27M BF16  B=8x2  (eff=32 KB/step)", cfg_27m, use_bf16=True,  micro_batch=8, accum=2)
    _bench_config("27M BF16  B=16x1 (eff=32 KB/step, single)", cfg_27m, use_bf16=True,  micro_batch=16, accum=1)
    _bench_config("27M BF16  B=16x2 (eff=64 KB/step, 2x batch)", cfg_27m, use_bf16=True,  micro_batch=16, accum=2)


if __name__ == "__main__":
    main()
