"""
60-Second Forensic Parity & RAM Audit:
  1. Prints exact M6B B0 (Base-Fair-20M) & R4c run_meta.json, 50.3 MB checkpoint metrics,
     batch size, grad_accum, step count, precision, LR, and dense preset specs.
  2. Isolates the exact source of V5-2's 4.55 GB RAM vs B0's 3.99 GB RAM (single-step B=8
     compiled vs separated B=8x2 grad-accum, full-rank CharHead, 4k/6k/8k vocab, d=320 vs 384).
"""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from brec.baselines import DenseBPEModel, get_dense_config
from brec.morphchar import MorphCharConfig, MorphCharModel
from brec.train import _optimizer_state_handles, build_compiled_dense_step, make_optimizer
from scripts.run_m8_morphchar import build_morphchar_trainer


def _print_run_audit(name: str, run_dir: Path):
    meta_p = run_dir / "run_meta.json"
    met_p = run_dir / "metrics.jsonl"
    print(f"\n--- {name} ({run_dir}) ---")
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        print("  run_meta.json:", json.dumps(meta, indent=2))
    else:
        print("  [missing run_meta.json]")
    if met_p.exists():
        lines = [json.loads(l) for l in met_p.read_text().splitlines() if l.strip()]
        print(f"  metrics.jsonl: {len(lines)} records")
        if lines:
            print("  first record :", lines[0])
        # Find records closest to 50.33 MB and final record
        eval_recs = [r for r in lines if "val_code_bpb" in r or "val_code" in r or "val_edu_bpb" in r]
        for r in eval_recs:
            mb = r.get("bytes_seen", 0) / 1e6
            if 40.0 <= mb <= 62.0:
                print(f"  ~50MB eval   : step={r.get('step')} mb={mb:.2f} rec={r}")
        if lines:
            print("  final record :", lines[-1])


def _bench_single_step_morphchar(label: str, cfg: MorphCharConfig, bpt: float, steps: int = 8):
    mx.clear_cache()
    mx.reset_peak_memory()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    lens = mx.full((cfg.vocab_size,), 3, dtype=mx.int32)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    opt = optim.AdamW(learning_rate=1.2e-3, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(model, x):
        loss, bpb, _ = model.compute_loss(x, lens, include_mtp=(cfg.mtp_heads > 0))
        return loss, bpb

    vg = nn.value_and_grad(m, loss_fn)
    state = [m.state, opt.state]

    def step_fn(x):
        (loss, bpb), grads = vg(m, x)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(m, grads)
        return loss, bpb, gnorm

    c_step = mx.compile(step_fn, inputs=state, outputs=state)
    batch = mx.random.randint(0, cfg.vocab_size, (8, cfg.seq_len), dtype=mx.int32)

    out = c_step(batch)
    mx.eval(m.state, opt.state, *out)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = c_step(batch)
        mx.eval(m.state, opt.state, *out)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * 8 * (cfg.seq_len - 1) * bpt) / dt
    params = m.count_parameters()["total"] / 1e6
    print(f"  {label:52s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def _bench_accum2_morphchar(label: str, cfg: MorphCharConfig, bpt: float, steps: int = 5):
    mx.clear_cache()
    mx.reset_peak_memory()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    lens = mx.full((cfg.vocab_size,), 3, dtype=mx.int32)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_morphchar_trainer(m, lens, peak_lr=1.2e-3, total_steps=100, warmup_steps=10)
    batch = mx.random.randint(0, cfg.vocab_size, (8, cfg.seq_len), dtype=mx.int32)

    l0, bp0, g0 = c_grad(batch)
    mx.eval(l0, bp0, g0)
    l1, bp1, g1 = c_grad(batch)
    mx.eval(l1, bp1, g1)
    gn, lr = c_apply(g0, g1)
    mx.eval(m.state, opt.state, gn, lr)

    t0 = time.perf_counter()
    for _ in range(steps):
        l0, bp0, g0 = c_grad(batch)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(batch)
        mx.eval(l1, bp1, g1)
        gn, lr = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * 16 * (cfg.seq_len - 1) * bpt) / dt
    params = m.count_parameters()["total"] / 1e6
    print(f"  {label:52s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def _bench_b0_exact(label: str, mtp_heads: int, use_bf16: bool, steps: int = 8):
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_dense_config("base-fair-20m")
    cfg.seq_len = 672
    cfg.mtp_heads = mtp_heads
    m = DenseBPEModel(cfg)
    if use_bf16:
        m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt = make_optimizer("dense", peak_lr=8e-4, weight_decay=0.1)
    handles = _optimizer_state_handles(opt, "dense")
    step_fn = build_compiled_dense_step(
        m, opt, bytes_per_token=3.0546, grad_clip=1.0, use_compile=True, is_soft_mtp=(mtp_heads > 0)
    )
    batch = mx.random.randint(0, cfg.vocab_size, (8, cfg.seq_len), dtype=mx.int32)
    out = step_fn(batch)
    mx.eval(m.state, *handles, *out)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = step_fn(batch)
        mx.eval(m.state, *handles, *out)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * 8 * (cfg.seq_len - 1) * 3.0546) / dt
    params = m.count_parameters()["total"] / 1e6
    print(f"  {label:52s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def main():
    print("====================================================================================")
    print("1. EXACT M6B BASELINE CONFIG & 50.3 MB CHECKPOINT AUDIT")
    print("====================================================================================")
    b0_cfg = get_dense_config("base-fair-20m")
    print("  base-fair-20m dataclass:", b0_cfg.__dict__)
    _print_run_audit("B0 (M6B 250M)", Path("runs/m6b_b0_base20m_250m"))
    _print_run_audit("R4c (M6B 250M)", Path("runs/m6b_r4c_bytehash_v2c_250m"))

    print("\n====================================================================================")
    print("2. M4 MAX RAM & SPEED FORENSICS: SINGLE-STEP B=8 vs SEPARATED B=8x2 & FULL-RANK HEAD")
    print("====================================================================================")
    print(f"  {'Configuration (B=8 microbatch)':52s} | {'Params':>6s} | {'Peak RAM':>8s} | {'Throughput':>13s}")
    print("  " + "-" * 89)

    _bench_b0_exact("B0: base-fair-20m (FP32, B=8x1, K=1, L=672)", mtp_heads=1, use_bf16=False)
    _bench_b0_exact("B0: base-fair-20m (BF16, B=8x1, K=1, L=672)", mtp_heads=1, use_bf16=True)

    c_v52 = MorphCharConfig(name="v52", vocab_size=4096, d_char=24, char_hidden=96, id_rank=128, d_model=384, n_layers=8, n_heads=6, n_kv_heads=2, d_ffn=768, kv_share_every=2, seq_len=800, mtp_heads=1)
    _bench_accum2_morphchar("V5-2 exact (FP32, B=8x2 accum, 4k, L=800)", c_v52, bpt=2.527)
    _bench_single_step_morphchar("V5-2 single-step (FP32, B=8x1, 4k, L=800)", c_v52, bpt=2.527)

    c_fr = MorphCharConfig(name="fr4k", vocab_size=4096, d_char=24, char_hidden=256, id_rank=192, d_model=384, n_layers=8, n_heads=6, n_kv_heads=2, d_ffn=768, kv_share_every=2, seq_len=800, mtp_heads=1)
    _bench_single_step_morphchar("FullRank-CharHead (FP32, B=8x1, 4k, r=192+256)", c_fr, bpt=2.527)

    c_d320 = MorphCharConfig(name="fr4k_d320", vocab_size=4096, d_char=24, char_hidden=192, id_rank=160, d_model=320, n_layers=8, n_heads=5, n_kv_heads=1, d_ffn=768, kv_share_every=2, seq_len=800, mtp_heads=1)
    _bench_single_step_morphchar("Lean-FullRank (FP32, B=8x1, d=320, 8L, 4k)", c_d320, bpt=2.527)

    c_8k_fr = MorphCharConfig(name="fr8k", vocab_size=8192, d_char=24, char_hidden=256, id_rank=192, d_model=384, n_layers=8, n_heads=6, n_kv_heads=2, d_ffn=768, kv_share_every=2, seq_len=736, mtp_heads=1)
    _bench_single_step_morphchar("FullRank-CharHead (FP32, B=8x1, 8k, L=736)", c_8k_fr, bpt=2.730)


if __name__ == "__main__":
    main()
