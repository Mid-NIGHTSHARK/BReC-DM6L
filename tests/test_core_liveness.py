import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from brec import BReCModel, get_config
from brec.synthetic import generate_algorithmic_corpus
from brec.train import _optimizer_state_handles, build_compiled_brec_step, make_optimizer


def test_1_core_liveness_depth_and_kv_sensitivity():
    print("\n=== LIVENESS TEST 1: Core Gradients, Depth Sensitivity (R=2 vs R=6), & KV Sensitivity ===")
    mx.random.seed(7)
    cfg = get_config("tiny")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    raw = generate_algorithmic_corpus(200, difficulty="train", seed=13)
    need = 4 * cfg.seq_len
    buf = (raw * ((need // len(raw)) + 1))[:need]
    x = mx.array(list(buf), dtype=mx.int32).reshape(4, cfg.seq_len)

    # 1. Depth sensitivity: changing R=2 -> R=6 MUST materially change output logits
    logits_r2, info_r2 = model(x, num_loops=2, training=False)
    logits_r6, info_r6 = model(x, num_loops=6, training=False, return_final_kv=True)
    logits_kv, _ = model(x, num_loops=6, training=False, kv_override=info_r6["core_stats"]["final_kv"])
    mx.eval(logits_r2, logits_r6, logits_kv)

    depth_diff = float(mx.mean(mx.abs(logits_r6 - logits_r2)).item())
    kv_diff = float(mx.mean(mx.abs(logits_r6 - logits_kv)).item())

    # 2. Core gradient liveness at Step 0
    def loss_fn(m, batch):
        total, _ = m.compute_loss(batch, num_loops=4, prior_weight=0.5, is_soft_mtp=True, training=True)
        return total

    _, grads = nn.value_and_grad(model, loss_fn)(model, x)
    mx.eval(grads)

    core_sq = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in tree_flatten(grads["core"]))
    byte_sq = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in tree_flatten(grads["byte_decoder"]))
    router_sq = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for _, v in tree_flatten(grads["chunker"]))

    core_norm = core_sq ** 0.5
    byte_norm = byte_sq ** 0.5
    router_norm = router_sq ** 0.5

    print(f"  mean_abs_logit_diff(R=2 vs R=6)       = {depth_diff:.4f}")
    print(f"  mean_abs_logit_diff(full vs sharedKV) = {kv_diff:.4f}")
    print(f"  Step-0 grad norms: core={core_norm:.4f} | byte_dec={byte_norm:.4f} | router={router_norm:.4f}")

    assert depth_diff > 0.02, f"Core is asleep! R=2 vs R=6 diff too small: {depth_diff}"
    assert kv_diff > 0.005, f"Core KV cache is asleep! full vs shared diff too small: {kv_diff}"
    assert core_norm > 0.1, f"Core gradient starved at Step 0: {core_norm}"
    assert router_norm > 0.05, f"Router gradient starved at Step 0: {router_norm}"


def test_2_fp32_m4max_38m_telemetry():
    print("\n=== LIVENESS TEST 2: Clean FP32 M4 Max Telemetry (BReC-38M, B=8, L=2048, R=4) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_config("38m")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    opt = make_optimizer("brec", peak_lr=6e-4, weight_decay=0.1)
    handles = _optimizer_state_handles(opt, "brec")
    step_fn = build_compiled_brec_step(
        model, opt, num_loops=4, is_soft_mtp=True, grad_clip=1.0, use_compile=True, use_prior=True
    )

    raw = generate_algorithmic_corpus(800, difficulty="train", seed=21)
    need = 8 * cfg.seq_len
    buf = (raw * ((need // len(raw)) + 1))[:need]
    batch = mx.array(list(buf), dtype=mx.int32).reshape(8, cfg.seq_len)
    pw = mx.array(0.5, dtype=mx.float32)

    out = step_fn(batch, pw)
    mx.eval(model.state, *handles, *out)

    t0 = time.perf_counter()
    for _ in range(4):
        out = step_fn(batch, pw)
        mx.eval(model.state, *handles, *out)
    dt = time.perf_counter() - t0

    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (4 * 8 * cfg.seq_len) / dt
    print(f"  BReC-38M FP32 (B=8) | peak_ram={peak_gb:.2f} GB | throughput={bps:,.0f} bytes/sec")
    assert peak_gb < 12.0
