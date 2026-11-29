import mlx.core as mx

from brec import BReCModel, get_config
from brec.chunking import parallel_ema_scan
from scripts.bench_m7a_primitives import (
    MultiScaleConvGLULayer,
    PrototypeV3Model,
    RGLRULayer,
    block_ema_scan,
)


def test_1_block_ema_scan_exactness_power_and_non_power_of_2():
    print("\n=== STAGE 0 TEST 1: BlockScan exactness vs parallel_ema_scan (L=256 & L=173) ===")
    mx.random.seed(11)
    for L in (256, 173):
        u = mx.random.normal((2, L, 32))
        a = mx.sigmoid(mx.random.normal((2, L, 32)))
        ref = parallel_ema_scan(u, a)
        got = block_ema_scan(u, a, block_size=32)
        mx.eval(ref, got)
        err = float(mx.max(mx.abs(ref - got)).item())
        print(f"  L={L:3d} | max_abs_err = {err:.2e}")
        assert err < 1e-5


def test_2_zero_attention_byte_shells_strict_causality():
    print("\n=== STAGE 0 TEST 2: Zero-Attention Byte Shells Strict Causality (0.00e+00) ===")
    mx.random.seed(22)
    x1 = mx.random.normal((2, 128, 64))
    x2 = mx.concatenate([x1[:, :-16, :], mx.random.normal((2, 16, 64))], axis=1)

    for name, layer in [
        ("MultiScaleConvGLU", MultiScaleConvGLULayer(64, 160)),
        ("ParallelRGLRU", RGLRULayer(64, 160, use_block_scan=False)),
        ("BlockScanRGLRU", RGLRULayer(64, 160, use_block_scan=True, block_size=32)),
    ]:
        mx.eval(layer.parameters())
        y1 = layer(x1)
        y2 = layer(x2)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :-16, :] - y2[:, :-16, :])).item())
        print(f"  {name:20s} | prefix_max_abs_diff = {leak:.2e}")
        assert leak < 1e-5


def test_3_max_chunks_640_non_power_of_2_and_v3_prototype_shape():
    print("\n=== STAGE 0 TEST 3: max_chunks=640 Compatibility & V3-0 Prototype Param Budget ===")
    mx.random.seed(33)
    cfg = get_config("bytehash-v2c-20m")
    cfg.seq_len = 256
    cfg.max_chunks = 640
    m = BReCModel(cfg)
    mx.eval(m.parameters())
    x = mx.random.randint(32, 122, (2, 256), dtype=mx.int32)
    logits, _ = m(x, num_loops=1, training=False)
    mx.eval(logits)
    assert logits.shape == (2, 256, 256)

    v3 = PrototypeV3Model(shell_type="block_rglru", d_byte=192, d_core=384, n_core=8)
    mx.eval(v3.parameters())
    p_m = v3.total_params() / 1e6
    loss = v3.compute_loss(x)
    mx.eval(loss)
    print(f"  V3-0 Prototype (8L d=384 Core + BlockScanRGLRU) | params={p_m:.2f}M | smoke_loss={float(loss.item()):.3f}")
    assert 9.0 <= p_m <= 13.0
