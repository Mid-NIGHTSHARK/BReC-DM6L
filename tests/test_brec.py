import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from brec import BReCModel, get_config
from brec.chunking import parallel_ema_scan
from brec.loss import soft_mtp_loss


def test_1_parameter_budgets_and_scaling_presets():
    print("\n=== TEST 1: Parameter Budgets ===")
    for name in ("tiny", "38m", "85m"):
        cfg = get_config(name)
        model = BReCModel(cfg)
        mx.eval(model.parameters())
        counts = model.count_parameters()
        print(
            f"  {cfg.name:10s} | total={counts['total']/1e6:6.2f}M "
            f"| byte+mtp={counts['byte_io_and_chunker']/1e6:5.2f}M "
            f"| core={counts['recurrent_core_total']/1e6:6.2f}M"
        )
        assert counts["total"] > 0
    # Verify 2B and 4B configs instantiate cleanly as metadata
    for big in ("2b", "4b"):
        cfg = get_config(big)
        assert cfg.d_core >= 3072


def test_2_parallel_ema_scan_exactness():
    print("\n=== TEST 2: Parallel EMA Scan Exactness ===")
    mx.random.seed(0)
    B, M, D = 2, 65, 16
    u = mx.random.normal((B, M, D))
    p = mx.sigmoid(mx.random.normal((B, M, 1)))
    p = mx.concatenate([mx.ones((B, 1, 1)), p[:, 1:, :]], axis=1)
    a = 1.0 - p

    fast_out = parallel_ema_scan(u, a)
    mx.eval(fast_out)

    # Naive sequential reference
    ref = np.zeros((B, M, D), dtype=np.float32)
    u_np = np.array(u, dtype=np.float32)
    a_np = np.array(a, dtype=np.float32)
    for m in range(M):
        ref[:, m, :] = u_np[:, m, :] if m == 0 else a_np[:, m, :] * ref[:, m - 1, :] + u_np[:, m, :]

    max_err = float(np.max(np.abs(np.array(fast_out) - ref)))
    print(f"  max_abs_err = {max_err:.2e}")
    assert max_err < 1e-4


def test_3_strict_causality_zero_future_leakage():
    print("\n=== TEST 3: Strict Causality (Zero Future Leakage) ===")
    mx.random.seed(42)
    cfg = get_config("tiny")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    L = 128
    x1 = mx.random.randint(32, 122, (2, L))
    # Perturb the final 16 bytes completely
    tail_flip = mx.random.randint(32, 122, (2, 16))
    x2 = mx.concatenate([x1[:, :-16], tail_flip], axis=1)

    logits1, _ = model(x1, num_loops=4, training=False)
    logits2, _ = model(x2, num_loops=4, training=False)
    mx.eval(logits1, logits2)

    prefix_diff = float(mx.max(mx.abs(logits1[:, :-16, :] - logits2[:, :-16, :])).item())
    print(f"  prefix_max_abs_diff = {prefix_diff:.2e}")
    assert prefix_diff < 1e-4, f"CAUSALITY LEAK DETECTED: {prefix_diff}"


def test_4_soft_mtp_kl_gradient_recovery_exactness():
    print("\n=== TEST 4: Soft-MTP KL Gradient-Recovery Exactness ===")
    mx.random.seed(7)
    B, T, D, V = 2, 16, 32, 64
    mtp_weight = 0.5
    K = 3

    ntp_h = mx.random.normal((B, T, D))
    mtp_hs = [mx.random.normal((B, T, D)) for _ in range(K)]
    W = mx.random.normal((V, D)) * 0.1
    targets = mx.random.randint(0, V, (B, T))

    # 1. Gradient via Soft-MTP straight-through trick
    def loss_soft(hs_list):
        total, _ = soft_mtp_loss(ntp_h, hs_list, W, targets, mtp_weight=mtp_weight, is_soft=True)
        return total

    grads_soft = mx.grad(loss_soft)(mtp_hs)

    # 2. Gradient via explicit KL(sg(q_ntp) || p_mtp)
    q_probs = mx.stop_gradient(mx.softmax(ntp_h @ W.T, axis=-1))

    def loss_explicit_kl(hs_list):
        kl_terms = []
        for idx, h_k in enumerate(hs_list):
            k = idx + 1
            log_p = nn.log_softmax(h_k[:, : T - k, :] @ W.T, axis=-1)
            q_k = q_probs[:, k:, :]
            # Cross-entropy against soft target q_k has identical gradient to KL(q_k || p)
            kl = -mx.mean(mx.sum(q_k * log_p, axis=-1))
            kl_terms.append(kl)
        return mtp_weight * mx.mean(mx.stack(kl_terms))

    grads_kl = mx.grad(loss_explicit_kl)(mtp_hs)
    mx.eval(grads_soft, grads_kl)

    max_diff = max(
        float(mx.max(mx.abs(gs - gk)).item()) for gs, gk in zip(grads_soft, grads_kl)
    )
    print(f"  max_grad_diff vs explicit KL = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Soft-MTP gradient mismatch: {max_diff}"


def test_5_parcae_contractive_stability_up_to_r16():
    print("\n=== TEST 5: Parcae Contractive Stability (R = 2, 4, 8, 16) ===")
    mx.random.seed(1)
    cfg = get_config("tiny")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    x = mx.random.randint(32, 122, (2, 128))
    for R in (2, 4, 8, 16):
        logits, info = model(x, num_loops=R, training=False)
        mx.eval(logits)
        cs = info["core_stats"]
        sr = float(cs["spectral_radius"].item())
        drift = float(cs["final_drift"].item())
        snorm = float(cs["state_norm"].item())
        has_nan = bool(mx.any(mx.isnan(logits)).item())
        print(f"  R={R:2d} | spectral_radius={sr:.4f} | drift={drift:.4f} | state_norm={snorm:.4f} | nan={has_nan}")
        assert not has_nan
        assert sr < 1.0
        assert snorm < 10.0


def test_6_benice_shared_kv_and_static_buckets():
    print("\n=== TEST 6: BeNice! Shared-KV Hook & Static Bucket Shapes ===")
    mx.random.seed(2)
    cfg = get_config("tiny")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    x_spaces = mx.full((2, cfg.seq_len), 32, dtype=mx.int32)
    x_rand = mx.random.randint(0, 256, (2, cfg.seq_len))

    logits_s, info_s = model(x_spaces, num_loops=4, training=False, return_final_kv=True)
    logits_r, info_r = model(x_rand, num_loops=4, training=False, return_final_kv=True)
    mx.eval(logits_s, logits_r)

    assert info_s["chunk_shape"] == (2, cfg.max_chunks, cfg.d_byte)
    assert info_r["chunk_shape"] == (2, cfg.max_chunks, cfg.d_byte)

    # Inject final loop's KV cache into all loops (BeNice! 1x KV mode)
    final_kv = info_r["core_stats"]["final_kv"]
    assert final_kv is not None and len(final_kv) == cfg.n_core_layers
    logits_shared, _ = model(x_rand, num_loops=4, training=False, kv_override=final_kv)
    mx.eval(logits_shared)
    assert not bool(mx.any(mx.isnan(logits_shared)).item())
    print(f"  static_chunk_shape={info_r['chunk_shape']} | shared_kv_layers={len(final_kv)} | PASS")


def test_7_overfit_and_m4max_38m_telemetry():
    print("\n=== TEST 7A: End-to-End Overfit Smoke Test (tiny) ===")
    mx.random.seed(99)
    cfg_tiny = get_config("tiny")
    model_t = BReCModel(cfg_tiny)
    mx.eval(model_t.parameters())

    sample = (
        b"def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
        * 12
    )[: cfg_tiny.seq_len]
    x = mx.array(np.frombuffer(sample, dtype=np.uint8).astype(np.int32))[None, :]
    x = mx.broadcast_to(x, (4, cfg_tiny.seq_len))

    optimizer = optim.AdamW(learning_rate=3e-3, weight_decay=0.01)

    def loss_fn(model, batch, step):
        prior_w = max(0.0, 1.0 - step / 20.0)
        total, metrics = model.compute_loss(batch, num_loops=3, prior_weight=prior_w, is_soft_mtp=True, training=True)
        return total, metrics

    loss_and_grad = nn.value_and_grad(model_t, loss_fn)
    bpb_start = None
    bpb_end = None
    for step in range(40):
        (loss, metrics), grads = loss_and_grad(model_t, x, step)
        if step == 0:
            router_grad_norm = float(mx.sqrt(mx.sum(grads["chunker"]["w_q"]["weight"] ** 2)).item())
            print(f"  step= 0 | router_w_q_grad_norm={router_grad_norm:.4e}")
            assert router_grad_norm > 0.0, "Router gradients vanished!"
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model_t, grads)
        mx.eval(model_t.parameters(), optimizer.state, loss, metrics["bpb"], metrics["mean_chunk_size"])
        if step == 0:
            bpb_start = float(metrics["bpb"].item())
        if step in (0, 19, 39):
            print(
                f"  step={step:2d} | loss={float(loss.item()):.3f} | bpb={float(metrics['bpb'].item()):.3f} "
                f"| chunk_sz={float(metrics['mean_chunk_size'].item()):.2f} "
                f"| overflow={float(metrics['overflow_frac'].item()):.2f}"
            )
        bpb_end = float(metrics["bpb"].item())

    assert bpb_end < bpb_start * 0.5, f"Model failed to learn: bpb {bpb_start:.3f} -> {bpb_end:.3f}"

    print("\n=== TEST 7B: Real M4 Max Telemetry (BReC-38M, B=4, L=2048, R=4, bf16) ===")
    mx.clear_cache()
    mx.reset_peak_memory()

    cfg_38m = get_config("38m")
    model_38m = BReCModel(cfg_38m)
    model_38m.set_dtype(mx.bfloat16)
    mx.eval(model_38m.parameters())

    opt_38m = optim.AdamW(learning_rate=3e-4, weight_decay=0.1)
    batch = mx.random.randint(32, 122, (4, cfg_38m.seq_len))

    def step_fn(model, inp):
        total, metrics = model.compute_loss(inp, num_loops=4, prior_weight=0.5, is_soft_mtp=True, training=True)
        return total, metrics

    vg = nn.value_and_grad(model_38m, step_fn)

    # 1 warmup step (Metal graph compilation)
    (loss, metrics), grads = vg(model_38m, batch)
    opt_38m.update(model_38m, grads)
    mx.eval(model_38m.parameters(), opt_38m.state, loss)

    # Timed 4 steps
    n_steps = 4
    t0 = time.perf_counter()
    for _ in range(n_steps):
        (loss, metrics), grads = vg(model_38m, batch)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt_38m.update(model_38m, grads)
        mx.eval(model_38m.parameters(), opt_38m.state, loss)
    dt = time.perf_counter() - t0

    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    bytes_per_sec = (n_steps * 4 * cfg_38m.seq_len) / dt
    print(
        f"  BReC-38M | peak_metal_ram={peak_gb:.2f} GB | throughput={bytes_per_sec:,.0f} bytes/sec "
        f"| chunk_sz={float(metrics['mean_chunk_size'].item()):.2f} "
        f"| overflow={float(metrics['overflow_frac'].item()):.2f}"
    )
    assert peak_gb < 22.0, f"Peak memory {peak_gb:.2f} GB too close to 24-27 GB M4 Max limit!"
