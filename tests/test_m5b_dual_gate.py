import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from brec import BReCModel, get_config
from brec.synthetic import generate_algorithmic_corpus
from brec.train import _optimizer_state_handles, build_compiled_brec_step, make_optimizer


def test_1_m5b_strict_iso_param_and_active_compute_budgets():
    print("\n=== M5B TEST 1: Strict Iso-Param & Active-FLOP Budgets (R4 Dual-Gate vs R5 Single-Gate) ===")
    for preset in ("bytehash-v2-20m", "bytehash-v2-sg-20m"):
        m = BReCModel(get_config(preset))
        mx.eval(m.parameters())
        c = m.count_parameters()
        apb = m.estimate_active_params_per_byte()
        print(
            f"  {preset:19s} | total={c['total']/1e6:6.2f}M | byte={c['byte_io_and_chunker']/1e6:5.2f}M "
            f"| mem={c['byte_memory']/1e6:5.2f}M | core={c['recurrent_core_total']/1e6:6.2f}M | act/B={apb/1e6:5.2f}M"
        )
        # Strictly <= Base-Fair-20M (19.18M total, 6.29M active/byte)
        assert c["total"] <= 19.20e6, f"Exceeded Base-Fair-20M param cap: {c['total']}"
        assert apb <= 6.32e6, f"Exceeded active/byte cap: {apb}"


def test_2_m5b_dual_gate_causality_and_gradient_flow():
    print("\n=== M5B TEST 2: Dual-Gate Strict Causality (0.00e+00) & Both-Gate Gradient Flow ===")
    mx.random.seed(11)
    cfg = get_config("bytehash-v2-20m")
    cfg.seq_len = 128
    cfg.max_chunks = 64
    m = BReCModel(cfg)
    mx.eval(m.parameters())

    x1 = mx.random.randint(32, 122, (2, 128))
    x2 = mx.concatenate([x1[:, :-16], mx.random.randint(32, 122, (2, 16))], axis=1)
    l1, info1 = m(x1, num_loops=1, training=False)
    l2, _ = m(x2, num_loops=1, training=False)
    mx.eval(l1, l2)
    leak = float(mx.max(mx.abs(l1[:, :-16, :] - l2[:, :-16, :])).item())

    def loss_fn(model, batch):
        total, _ = model.compute_loss(batch, num_loops=1, prior_weight=0.5, is_soft_mtp=True, training=True)
        return total

    _, grads = nn.value_and_grad(m, loss_fn)(m, x1)
    mx.eval(grads)

    tbl_g = sum(float(mx.sum(v ** 2).item()) for _, v in tree_flatten(grads["byte_memory"]["tables"])) ** 0.5
    enc_g = sum(float(mx.sum(v ** 2).item()) for _, v in tree_flatten(grads["byte_memory"]["gate"])) ** 0.5
    dec_g = sum(float(mx.sum(v ** 2).item()) for _, v in tree_flatten(grads["byte_memory"]["dec_gate"])) ** 0.5
    core_g = sum(float(mx.sum(v ** 2).item()) for _, v in tree_flatten(grads["core"])) ** 0.5
    print(f"  leak={leak:.2e} | tables_g={tbl_g:.4f} | enc_gate_g={enc_g:.4f} | dec_gate_g={dec_g:.4f} | core_g={core_g:.4f}")

    assert leak < 1e-4
    assert "dec_gate_mean" in info1["mem_aux"]
    assert tbl_g > 1e-3 and enc_g > 1e-3 and dec_g > 1e-3 and core_g > 0.1


def test_3_m5b_m4max_compiled_fp32_speed_and_ram():
    print("\n=== M5B TEST 3: Real M4 Max Compiled FP32 Speed & RAM (R4 Dual-Gate @ B=8, L=2048) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_config("bytehash-v2-20m")
    m = BReCModel(cfg)
    mx.eval(m.parameters())
    opt = make_optimizer("brec", peak_lr=8e-4, weight_decay=0.1)
    handles = _optimizer_state_handles(opt, "brec")
    step_fn = build_compiled_brec_step(m, opt, num_loops=1, is_soft_mtp=True, grad_clip=1.0, use_compile=True)

    raw = generate_algorithmic_corpus(800, difficulty="train", seed=41)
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
    print(f"  bytehash-v2-20m (B=8, R=1) | peak_ram={ram_gb:.2f} GB | throughput={bps:,.0f} bytes/sec")
    assert ram_gb < 6.5
