import time
import mlx.core as mx
import mlx.nn as nn

from brec import BReCModel, get_config
from brec.synthetic import generate_algorithmic_corpus
from brec.train import _optimizer_state_handles, build_compiled_brec_step, make_optimizer


def test_1_r4b_exact_param_parity_and_core_cond_gate_isolation():
    print("\n=== M6A TEST 1: R4b Param Parity & Core-Conditioned Gate 2 Zero-Skip Isolation ===")
    mx.random.seed(17)
    cfg = get_config("bytehash-v2b-20m")
    m = BReCModel(cfg)
    mx.eval(m.parameters())

    c = m.count_parameters()
    apb = m.estimate_active_params_per_byte()
    print(f"  bytehash-v2b-20m | total={c['total']/1e6:6.2f}M | act/B={apb/1e6:5.2f}M | drop={cfg.byte_memory_dropout}")
    assert c["total"] <= 19.20e6
    assert apb <= 6.32e6
    assert cfg.byte_memory_core_cond_dec is True

    # Mathematical isolation proof: changing h (via z_skip) while holding y_core & m fixed
    # MUST change alpha_dec by EXACTLY 0.00e+00, while changing y_core MUST change alpha_dec!
    h1 = mx.random.normal((2, 32, cfg.d_byte))
    h2 = mx.random.normal((2, 32, cfg.d_byte))
    y_core1 = mx.random.normal((2, 32, cfg.d_byte))
    y_core2 = mx.random.normal((2, 32, cfg.d_byte))
    m_vec = mx.random.normal((2, 32, cfg.d_byte))

    _, a_h1_c1 = m.byte_memory.apply_dec_gate(h1, m_vec, query=y_core1)
    _, a_h2_c1 = m.byte_memory.apply_dec_gate(h2, m_vec, query=y_core1)
    _, a_h1_c2 = m.byte_memory.apply_dec_gate(h1, m_vec, query=y_core2)
    mx.eval(a_h1_c1, a_h2_c1, a_h1_c2)

    skip_diff = float(mx.max(mx.abs(a_h1_c1 - a_h2_c1)).item())
    core_diff = float(mx.mean(mx.abs(a_h1_c1 - a_h1_c2)).item())
    print(f"  dec_gate alpha sensitivity | to z_skip={skip_diff:.2e} (must be 0) | to y_core={core_diff:.4f}")
    assert skip_diff == 0.0, f"Gate 2 leaked z_skip: {skip_diff}"
    assert core_diff > 0.01, f"Gate 2 insensitive to y_core: {core_diff}"


def test_2_r4b_causality_and_compiled_dropout_freshness():
    print("\n=== M6A TEST 2: R4b Strict Causality (0.00e+00) & Fresh Compiled Dropout Masks ===")
    mx.random.seed(23)
    cfg = get_config("bytehash-v2b-20m")
    cfg.seq_len = 128
    cfg.max_chunks = 64
    m = BReCModel(cfg)
    mx.eval(m.parameters())

    # 1. Strict causality & deterministic eval (training=False)
    x1 = mx.random.randint(32, 122, (2, 128))
    x2 = mx.concatenate([x1[:, :-16], mx.random.randint(32, 122, (2, 16))], axis=1)
    l1a, _ = m(x1, num_loops=1, training=False)
    l1b, _ = m(x1, num_loops=1, training=False)
    l2, _ = m(x2, num_loops=1, training=False)
    mx.eval(l1a, l1b, l2)
    det_diff = float(mx.max(mx.abs(l1a - l1b)).item())
    leak = float(mx.max(mx.abs(l1a[:, :-16, :] - l2[:, :-16, :])).item())
    print(f"  eval_determinism_diff={det_diff:.2e} | causality_leak={leak:.2e}")
    assert det_diff == 0.0
    assert leak < 1e-4

    # 2. Fresh random masks inside mx.compile (mx.random.state properly wired)
    def loss_only(batch):
        loss, _ = m.compute_loss(batch, num_loops=1, prior_weight=0.0, training=True, use_prior=False)
        return loss

    state = [m.state, mx.random.state]
    compiled_loss = mx.compile(loss_only, inputs=state, outputs=state)
    v1 = compiled_loss(x1)
    mx.eval(state, v1)
    v2 = compiled_loss(x1)
    mx.eval(state, v2)
    mask_diff = abs(float(v1.item()) - float(v2.item()))
    print(f"  compiled dropout step1 vs step2 loss diff = {mask_diff:.5f} (must be > 0)")
    assert mask_diff > 1e-5, "mx.random.state failed to advance inside mx.compile!"


def test_3_r4b_m4max_compiled_fp32_speed_and_ram():
    print("\n=== M6A TEST 3: Real M4 Max Compiled FP32 Speed & RAM (R4b @ B=8, L=2048) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_config("bytehash-v2b-20m")
    m = BReCModel(cfg)
    mx.eval(m.parameters())
    opt = make_optimizer("brec", peak_lr=8e-4, weight_decay=0.1, hash_lr_mult=3.0)
    handles = _optimizer_state_handles(opt, "brec")
    step_fn = build_compiled_brec_step(m, opt, num_loops=1, is_soft_mtp=True, grad_clip=1.0, use_compile=True)

    raw = generate_algorithmic_corpus(800, difficulty="train", seed=51)
    need = 8 * cfg.seq_len
    batch = mx.array(list((raw * ((need // len(raw)) + 1))[:need]), dtype=mx.int32).reshape(8, cfg.seq_len)
    pw = mx.array(0.5, dtype=mx.float32)

    out = step_fn(batch, pw)
    mx.eval(m.state, *handles, mx.random.state, *out)
    t0 = time.perf_counter()
    for _ in range(4):
        out = step_fn(batch, pw)
        mx.eval(m.state, *handles, mx.random.state, *out)
    dt = time.perf_counter() - t0
    ram_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (4 * 8 * cfg.seq_len) / dt
    print(f"  bytehash-v2b-20m (B=8, R=1) | peak_ram={ram_gb:.2f} GB | throughput={bps:,.0f} bytes/sec")
    assert ram_gb < 6.5
