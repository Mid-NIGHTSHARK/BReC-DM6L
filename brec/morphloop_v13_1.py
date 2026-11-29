"""
BReC-v13.1 (Bug-Free AMP-Safe MorphLoop):
  - Subclasses MorphLoopV13AnytimeModel with 100% identical math and parameter count.
  - Fixes MLX's mx.compile 0-dim BF16 scalar bug permanently by storing char_alpha and
    rec.step_scale as 1-D shape (1,) tensors instead of 0-dim scalars.
  - Provides validated 7M and 18M (n_kv_heads=5, d_head=64) configs.
"""
import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from brec.morphloop_v13 import MorphLoopV13Config, make_v13_18m_config
from brec.morphloop_v13_anytime import MorphLoopV13AnytimeModel


def make_v13_1_7m_config(seq_len: int = 736) -> MorphLoopV13Config:
    return MorphLoopV13Config(name="brec-v13.1-7m", seq_len=seq_len)


def make_v13_1_18m_config(seq_len: int = 736) -> MorphLoopV13Config:
    cfg = make_v13_18m_config(seq_len=seq_len)
    cfg.name = "brec-v13.1-18m"
    cfg.n_kv_heads = 5  # 2:1 GQA (10 % 5 == 0), optimal d_head=64 & 320-dim Global-NoPE KV
    return cfg


def assert_no_zero_dim_params(module) -> None:
    """Hard guard preventing MLX's mx.compile 0-dim BF16 scalar corruption bug."""
    bad = [k for k, v in tree_flatten(module.trainable_parameters()) if isinstance(v, mx.array) and v.ndim == 0]
    if bad:
        raise ValueError(
            f"Found 0-dim trainable scalar parameter(s) {bad}. "
            "Use shape (1,) 1-D arrays to avoid MLX mx.compile BF16 scalar corruption."
        )


class MorphLoopV131Model(MorphLoopV13AnytimeModel):
    """AMP-safe BReC-v13.1: guarantees all trainable parameters have ndim >= 1."""

    def __init__(self, cfg: MorphLoopV13Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        # Replace 0-dim scalars with 1-D (1,) arrays (identical broadcasting, 100% mx.compile BF16-safe)
        self.char_alpha = mx.ones((1,), dtype=mx.float32)
        self.rec.step_scale = mx.ones((1,), dtype=mx.float32)
        assert_no_zero_dim_params(self)
