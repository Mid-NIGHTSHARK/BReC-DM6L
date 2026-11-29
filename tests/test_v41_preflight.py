import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from brec import BReCModel, get_config
from brec.baselines import DenseBPEModel, get_dense_config
from brec.synthetic import generate_algorithmic_corpus
from brec.train import (
    _optimizer_state_handles,
    build_compiled_brec_step,
    build_compiled_dense_step,
    make_optimizer,
)


def test_1_v41_parameter_and_flop_parity():
    print("\n=== V4.1 TEST 1: Parameter & Active-Compute Parity ===")
    m_brec = BReCModel(get_config("20m"))
    m_d20 = DenseBPEModel(get_dense_config("base-fair-20m"))
    m_d36 = DenseBPEModel(get_dense_config("base-fair-36m"))
    mx.eval(m_brec.parameters(), m_d20.parameters(), m_d36.parameters())

    c_b = m_brec.count_parameters()
    c_20 = m_d20.count_parameters()
    c_36 = m_d36.count_parameters()

    print(
        f"  BReC-v4.1-20M    | total={c_b['total']/1e6:6.2f}M | byte={c_b['byte_io_and_chunker']/1e6:5.2f}M "
        f"| core={c_b['recurrent_core_total']/1e6:6.2f}M | active/byte={m_brec.estimate_active_params_per_byte()/1e6:5.2f}M"
    )
    print(
        f"  Base-Fair-20M    | total={c_20['total']/1e6:6.2f}M (non-emb={c_20['non_embedding']/1e6:5.2f}M) "
        f"| active/byte={m_d20.estimate_active_params_per_byte(3.0505)/1e6:5.2f}M"
    )
    print(
        f"  Base-Fair-36M    | total={c_36['total']/1e6:6.2f}M (non-emb={c_36['non_embedding']/1e6:5.2f}M) "
        f"| active/byte={m_d36.estimate_active_params_per_byte(3.0505)/1e6:5.2f}M"
    )
    assert 17e6 <= c_b["total"] <= 22e6
    assert 17e6 <= c_20["total"] <= 22e6
    assert m_brec.cfg.linear_adapters is True


def test_2_v41_causality_contraction_and_dense_soft_mtp():
    print("\n=== V4.1 TEST 2: Causality, Contraction (R=1..16), & Dense Soft-MTP ===")
    mx.random.seed(42)
    cfg = get_config("20m")
    cfg.seq_len = 256
    cfg.max_chunks = 96
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    x1 = mx.random.randint(32, 122, (2, 256))
    x2 = mx.concatenate([x1[:, :-16], mx.random.randint(32, 122, (2, 16))], axis=1)
    l1, _ = model(x1, num_loops=4, training=False)
    l2, info = model(x2, num_loops=4, training=False)
    l16, info16 = model(x1, num_loops=16, training=False)
    mx.eval(l1, l2, l16)

    leak = float(mx.max(mx.abs(l1[:, :-16, :] - l2[:, :-16, :])).item())
    sr = float(info16["core_stats"]["spectral_radius"].item())
    drift16 = float(info16["core_stats"]["final_drift"].item())
    print(f"  causality_leak={leak:.2e} | spectral_radius={sr:.4f} | drift@R16={drift16:.4f}")
    assert leak < 1e-4
    assert 0.90 < sr < 0.97

    # Verify DenseBPEModel Soft-MTP head receives clean gradients
    d_cfg = get_dense_config("base-fair-20m")
    d_cfg.seq_len = 64
    d_cfg.vocab_size = 512
    d_model = DenseBPEModel(d_cfg)
    mx.eval(d_model.parameters())
    toks = mx.random.randint(0, 512, (2, 64))

    def d_loss(m, b):
        loss, _ = m.compute_loss(b, bytes_per_token=3.0505, is_soft_mtp=True)
        return loss

    loss_val, d_grads = nn.value_and_grad(d_model, d_loss)(d_model, toks)
    mx.eval(loss_val, d_grads)
    mtp_gnorm = sum(float(mx.sum(v ** 2).item()) for _, v in tree_flatten(d_grads["mtp_heads"])) ** 0.5
    print(f"  Base-Fair-20M Soft-MTP loss={float(loss_val.item()):.3f} | mtp_head_grad_norm={mtp_gnorm:.4f}")
    assert mtp_gnorm > 0.0


def test_3_m4max_fp32_speed_and_ram_comparison():
    print("\n=== V4.1 TEST 3: Real M4 Max FP32 Speed & RAM (BReC-v4.1-20M vs Base-Fair-20M, B=8) ===")
    raw = generate_algorithmic_corpus(800, difficulty="train", seed=19)

    # 1. BReC-v4.1-20M
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg_b = get_config("20m")
    m_b = BReCModel(cfg_b)
    mx.eval(m_b.parameters())
    opt_b = make_optimizer("brec", peak_lr=8e-4, weight_decay=0.1)
    h_b = _optimizer_state_handles(opt_b, "brec")
    step_b = build_compiled_brec_step(m_b, opt_b, num_loops=3, is_soft_mtp=True, grad_clip=1.0, use_compile=True)
    need = 8 * cfg_b.seq_len
    batch_b = mx.array(list((raw * ((need // len(raw)) + 1))[:need]), dtype=mx.int32).reshape(8, cfg_b.seq_len)
    pw = mx.array(0.3, dtype=mx.float32)

    out = step_b(batch_b, pw)
    mx.eval(m_b.state, *h_b, *out)
    t0 = time.perf_counter()
    for _ in range(4):
        out = step_b(batch_b, pw)
        mx.eval(m_b.state, *h_b, *out)
    dt_b = time.perf_counter() - t0
    ram_b = mx.get_peak_memory() / (1024 ** 3)
    bps_b = (4 * 8 * cfg_b.seq_len) / dt_b
    print(f"  BReC-v4.1-20M (R=3, B=8) | peak_ram={ram_b:.2f} GB | throughput={bps_b:,.0f} bytes/sec")

    # 2. Base-Fair-20M (+ Soft-MTP, seq_len=672 ~= 2050 bytes)
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg_d = get_dense_config("base-fair-20m")
    m_d = DenseBPEModel(cfg_d)
    mx.eval(m_d.parameters())
    opt_d = make_optimizer("dense", peak_lr=8e-4, weight_decay=0.1)
    h_d = _optimizer_state_handles(opt_d, "dense")
    step_d = build_compiled_dense_step(m_d, opt_d, bytes_per_token=3.0505, grad_clip=1.0, use_compile=True)
    batch_d = mx.random.randint(0, cfg_d.vocab_size, (8, cfg_d.seq_len))

    out_d = step_d(batch_d)
    mx.eval(m_d.state, *h_d, *out_d)
    t0 = time.perf_counter()
    for _ in range(4):
        out_d = step_d(batch_d)
        mx.eval(m_d.state, *h_d, *out_d)
    dt_d = time.perf_counter() - t0
    ram_d = mx.get_peak_memory() / (1024 ** 3)
    bps_d = (4 * 8 * cfg_d.seq_len * 3.0505) / dt_d
    print(f"  Base-Fair-20M (L=672, B=8)| peak_ram={ram_d:.2f} GB | throughput={bps_d:,.0f} bytes/sec")
    assert ram_b < 8.0
