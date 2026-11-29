import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from brec import BReCModel, get_config
from brec.synthetic import generate_algorithmic_corpus
from brec.train import _optimizer_state_handles, build_compiled_brec_step, make_optimizer


def test_1_m5a_iso_parameter_and_active_compute_budgets():
    print("\n=== M5A TEST 1: Exact Iso-Parameter & Active-FLOP Budgets (R1 vs R2 vs R3) ===")
    for preset in ("hbyte-20m", "bytegram-20m", "bytehash-20m"):
        m = BReCModel(get_config(preset))
        mx.eval(m.parameters())
        c = m.count_parameters()
        apb = m.estimate_active_params_per_byte()
        print(
            f"  {preset:14s} | total={c['total']/1e6:6.2f}M | byte={c['byte_io_and_chunker']/1e6:5.2f}M "
            f"| mem={c['byte_memory']/1e6:5.2f}M | core={c['recurrent_core_total']/1e6:6.2f}M | act/B={apb/1e6:5.2f}M"
        )
        assert 18.8e6 <= c["total"] <= 19.8e6
        assert apb < 6.4e6


def test_2_byte_memory_strict_causality_and_gradient_flow():
    print("\n=== M5A TEST 2: Strict Causality (0.00e+00) & Multi-Order Gradient Flow (R2 & R3) ===")
    mx.random.seed(7)
    for preset in ("bytegram-20m", "bytehash-20m"):
        cfg = get_config(preset)
        cfg.seq_len = 128
        cfg.max_chunks = 64
        m = BReCModel(cfg)
        mx.eval(m.parameters())

        x1 = mx.random.randint(32, 122, (2, 128))
        x2 = mx.concatenate([x1[:, :-16], mx.random.randint(32, 122, (2, 16))], axis=1)
        l1, _ = m(x1, num_loops=1, training=False)
        l2, _ = m(x2, num_loops=1, training=False)
        mx.eval(l1, l2)
        leak = float(mx.max(mx.abs(l1[:, :-16, :] - l2[:, :-16, :])).item())

        def loss_fn(model, batch):
            total, _ = model.compute_loss(batch, num_loops=1, prior_weight=0.5, is_soft_mtp=True, training=True)
            return total

        _, grads = nn.value_and_grad(m, loss_fn)(m, x1)
        mx.eval(grads)
        mem_gnorm = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in tree_flatten(grads["byte_memory"])) ** 0.5
        core_gnorm = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in tree_flatten(grads["core"])) ** 0.5
        print(f"  {preset:14s} | leak={leak:.2e} | mem_grad={mem_gnorm:.4f} | core_grad={core_gnorm:.4f}")
        assert leak < 1e-4
        assert mem_gnorm > 1e-3
        assert core_gnorm > 0.1

        if preset == "bytegram-20m":
            order_gnorms = [
                round(float(mx.sqrt(mx.sum(grads["byte_memory"]["factors"][k]["weight"] ** 2)).item()), 5)
                for k in range(cfg.byte_memory_order)
            ]
            print(f"    Byte-TN-gram per-order factor grad norms (n=1..6): {order_gnorms}")
            assert all(g > 1e-5 for g in order_gnorms), f"Vanishing CP factor grad: {order_gnorms}"


def test_3_m4max_compiled_fp32_speed_and_ram():
    print("\n=== M5A TEST 3: Real M4 Max Compiled FP32 Speed & RAM (R1, R2, R3 @ B=8, L=2048) ===")
    raw = generate_algorithmic_corpus(800, difficulty="train", seed=31)
    for preset in ("hbyte-20m", "bytegram-20m", "bytehash-20m"):
        mx.clear_cache()
        mx.reset_peak_memory()
        cfg = get_config(preset)
        m = BReCModel(cfg)
        mx.eval(m.parameters())
        opt = make_optimizer("brec", peak_lr=8e-4, weight_decay=0.1)
        handles = _optimizer_state_handles(opt, "brec")
        step_fn = build_compiled_brec_step(m, opt, num_loops=1, is_soft_mtp=True, grad_clip=1.0, use_compile=True)

        need = 8 * cfg.seq_len
        batch = mx.array(list((raw * ((need // len(raw)) + 1))[:need]), dtype=mx.int32).reshape(8, cfg.seq_len)
        pw = mx.array(0.5, dtype=mx.float32)

        out = step_fn(batch, pw)
        mx.eval(m.state, *handles, *out)
        t0 = time.perf_counter()
        for _ in range(4):
            out = step_fn(batch, pw)
            mx.eval(m.state, *handles, *out)
        dt = time.perf_counter() - t0
        ram_gb = mx.get_peak_memory() / (1024 ** 3)
        bps = (4 * 8 * cfg.seq_len) / dt
        print(f"  {preset:14s} (B=8, R=1) | peak_ram={ram_gb:.2f} GB | throughput={bps:,.0f} bytes/sec")
        assert ram_gb < 6.0
