"""
Stage 14B: 15-Second Mixed-Precision (FP32 Master Weights + BF16 Compute) Verification
for MorphChar-v4-27M on Apple M4 Max:
  1. Verifies low-LR (1e-4) weight updates do NOT underflow (vs pure BF16 weights).
  2. Benchmarks Peak RAM & Throughput for FP32-Master + BF16-Compute at B=16x2 (64 KB/step).
"""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.muon import Muon
from brec.pareto_m12 import MorphCharTinyConfig, MorphCharV4TinyModel
from scripts.run_m12_pareto import _is_muon_hidden_matrix


def _cast_fp32_to_bf16(tree):
    return tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, tree)


def _cast_bf16_to_fp32(tree):
    return tree_map(lambda a: a.astype(mx.float32) if a.dtype == mx.bfloat16 else a, tree)


def main():
    cfg = MorphCharTinyConfig(
        name="morphchar-v4-27m",
        vocab_size=8192,
        max_token_bytes=12,
        d_char=24,
        char_hidden=256,
        id_rank=256,
        d_model=512,
        n_layers=10,
        n_heads=8,
        n_kv_heads=2,
        d_ffn=1792,
        kv_share_every=2,
        use_qk_norm=True,
        seq_len=736,
        mtp_heads=1,
    )
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    lens_mx = mx.full((cfg.vocab_size,), 3, dtype=mx.int32)

    print("================================================================================")
    print("1. LOW-LR (1e-4) UPDATE PRECISION: PURE BF16 WEIGHTS vs FP32-MASTER + BF16-AMP")
    print("================================================================================")
    mx.random.seed(7)
    x_small = mx.random.randint(0, cfg.vocab_size, (2, 64), dtype=mx.int32)

    # Pure BF16 weights test at lr=1e-4
    m_bf16 = MorphCharV4TinyModel(cfg, vb)
    m_bf16.set_dtype(mx.bfloat16)
    mx.eval(m_bf16.parameters())
    w0_bf16 = np.asarray(m_bf16.layers[0].q_proj.weight.astype(mx.float32)).copy()
    opt_b = optim.AdamW(learning_rate=1e-4, weight_decay=0.0)
    _, grads_b = nn.value_and_grad(m_bf16, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True)[0])(m_bf16, x_small)
    opt_b.update(m_bf16, grads_b)
    mx.eval(m_bf16.parameters())
    w1_bf16 = np.asarray(m_bf16.layers[0].q_proj.weight.astype(mx.float32))
    changed_bf16 = 100.0 * float(np.mean(w1_bf16 != w0_bf16))

    # FP32 Master Weights + BF16 Compute test at lr=1e-4
    mx.random.seed(7)
    m_amp = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m_amp.parameters())
    w0_amp = np.asarray(m_amp.layers[0].q_proj.weight).copy()
    opt_a = optim.AdamW(learning_rate=1e-4, weight_decay=0.0)

    def amp_loss_fn(bf16_params, x):
        m_amp.update(bf16_params)
        loss, bpb, _ = m_amp.compute_loss(x, lens_mx, include_mtp=True)
        return loss, bpb

    vg_amp = mx.value_and_grad(amp_loss_fn)
    p_fp32 = m_amp.trainable_parameters()
    p_bf16 = _cast_fp32_to_bf16(p_fp32)
    (_, _), grads_bf16 = vg_amp(p_bf16, x_small)
    m_amp.update(p_fp32)
    opt_a.update(m_amp, _cast_bf16_to_fp32(grads_bf16))
    mx.eval(m_amp.parameters())
    w1_amp = np.asarray(m_amp.layers[0].q_proj.weight)
    changed_amp = 100.0 * float(np.mean(w1_amp != w0_amp))

    print(f"  Pure BF16 weights @ lr=1e-4 : {changed_bf16:5.1f}% of q_proj weights actually updated")
    print(f"  FP32-Master + BF16 @ lr=1e-4: {changed_amp:5.1f}% of q_proj weights actually updated")

    print("\n================================================================================")
    print("2. FP32-MASTER + BF16-COMPUTE SPEED & RAM BENCHMARK (27.00M, B=16x2 = 64KB/step)")
    print("================================================================================")
    mx.clear_cache()
    mx.reset_peak_memory()
    m = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m.parameters())

    muon_sched = optim.cosine_decay(1.5e-3, 100, 1.5e-4)
    adam_sched = optim.cosine_decay(1.0e-3, 100, 1.0e-4)
    opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.08, nesterov=True, ns_steps=5)
    opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_hidden_matrix])

    def loss_bf16(bf16_params, x):
        m.update(bf16_params)
        loss, bpb, _ = m.compute_loss(x, lens_mx, include_mtp=True)
        return loss, bpb

    vg = mx.value_and_grad(loss_bf16)

    def micro_grad_amp(bf16_params, x):
        (loss, bpb), g_bf16 = vg(bf16_params, x)
        return loss, bpb, g_bf16

    def apply_fp32(g0_bf16, g1_bf16):
        grads = tree_map(lambda a, b: 0.5 * (a.astype(mx.float32) + b.astype(mx.float32)), g0_bf16, g1_bf16)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(m, grads)
        return gnorm, opt_muon.learning_rate

    c_grad = mx.compile(micro_grad_amp)
    c_apply = mx.compile(apply_fp32, inputs=[m.state, opt.state], outputs=[m.state, opt.state])
    batch = mx.random.randint(0, cfg.vocab_size, (16, cfg.seq_len), dtype=mx.int32)

    def run_one_step():
        p_fp32_saved = m.trainable_parameters()
        p_bf16_cur = _cast_fp32_to_bf16(p_fp32_saved)
        mx.eval(p_bf16_cur)
        l0, bp0, g0 = c_grad(p_bf16_cur, batch)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(p_bf16_cur, batch)
        mx.eval(l1, bp1, g1)
        m.update(p_fp32_saved)
        gn, lr = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr)
        return bp0, gn

    # Warmup + 6 timed steps
    run_one_step()
    t0 = time.perf_counter()
    for _ in range(6):
        bp0, gn = run_one_step()
    dt = time.perf_counter() - t0
    ram_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (6 * 32 * (cfg.seq_len - 1) * 2.7610) / max(1e-6, dt)
    print(f"  27M FP32-Master + BF16-AMP (B=16x2, 64KB/step) | Peak RAM = {ram_gb:.2f} GB | Speed = {bps:,.0f} B/s | bpb={float(bp0.item()):.3f} | gnorm={float(gn.item()):.2f}")


if __name__ == "__main__":
    main()
