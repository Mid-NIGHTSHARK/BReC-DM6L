from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.morphloop_v2 import MorphLoopV2Config, MorphLoopV2Model


def test_1_morphloop_v2_test_time_depth_extrapolation_r1_to_r4():
    print("\n=== M16 TEST 1: MorphLoop-v2 Test-Time Depth Scaling (R=1..4) ===")
    mx.random.seed(7)
    cfg = MorphLoopV2Config(vocab_size=256, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3)
    vb = np.random.randint(32, 122, size=(256, 12), dtype=np.int32)
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())

    x = mx.random.randint(0, 256, (2, 24), dtype=mx.int32)
    outs = []
    for r in (1, 2, 3, 4):
        y = m(x, n_loops_override=r)
        mx.eval(y)
        assert y.shape == (2, 24, 256)
        assert not bool(mx.any(mx.isnan(y)).item())
        outs.append(y)
    diff_34 = float(mx.max(mx.abs(outs[3] - outs[2])).item())
    print(f"  R=1..4 valid shapes & zero NaNs | max|y(R=4)-y(R=3)| = {diff_34:.4f}")
    assert diff_34 > 1e-4


def test_2_morphloop_v2_checkpoint_save_reload_exact():
    print("\n=== M16 TEST 2: MorphLoop-v2 Checkpoint Save & Reload Exactness (0.00e+00) ===")
    mx.random.seed(11)
    cfg = MorphLoopV2Config(vocab_size=256, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3)
    vb = np.random.randint(32, 122, size=(256, 12), dtype=np.int32)
    m1 = MorphLoopV2Model(cfg, vb)
    mx.eval(m1.parameters())
    x = mx.random.randint(0, 256, (1, 16), dtype=mx.int32)
    y1 = m1(x)
    mx.eval(y1)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v91.safetensors"
        m1.save_weights(str(p))
        m2 = MorphLoopV2Model(cfg, vb)
        m2.load_weights(str(p))
        mx.eval(m2.parameters())
        y2 = m2(x)
        mx.eval(y2)
        diff = float(mx.max(mx.abs(y1 - y2)).item())
        print(f"  save_reload_max_diff = {diff:.2e}")
        assert diff == 0.0
