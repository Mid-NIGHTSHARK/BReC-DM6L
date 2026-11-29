"""
Milestone 37 (Track A — BReC-v15 Round 5 Final Selection Gate, NO BLD):
Runs our three cleanest un-handicapped KDA variants from Step 0:
  - Lab 37-A: BReCV15AKDABLDModel (Zero-6D Uniform-0.88 Crisp-Reset -3.5 KDA-FG2, use_fg2=True from Step 0)
  - Lab 37-B: BReCV15BKDAScalarWVModel (Exact 37-A with 4-dim SCALAR value-write beta_v to isolate Passkey vs 128-dim w_v)
  - Lab 37-C: BReCV15CSWKDABLDModel (Nov-24 SWKDA Pseudo-Query W=4 SWA on Q,K,V, use_fg2=True from Step 0)
"""
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v15_r4_lab import (
    BReCV15AKDABLDModel,
    BReCV15CSWKDABLDModel,
    UniformFastKDAFG2Branch,
    _BLDBaseV15Model,
)


class UniformKDAScalarWVBranch(UniformFastKDAFG2Branch):
    """Exact Zero-6D Uniform KDA-FG2 (-3.5) with 4-dim SCALAR value-write beta_v (preserves intact OOD values)."""

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        self.fg2_gate_bv = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bv.bias = mx.full((n_heads,), -1.0)

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.5))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -3.5, -1e-5)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        bv_s = mx.sigmoid(self.fg2_gate_bv(h).transpose(0, 2, 1).astype(mx.float32))  # (B, H, L)
        w_v = mx.broadcast_to(bv_s[..., None], (B, H, L, D))
        return q, k, v, log_a, beta_k, w_v


class BReCV15BKDAScalarWVModel(_BLDBaseV15Model):
    """Lab 37-B: Zero-6D Uniform KDA-FG2 (-3.5) with 4-dim SCALAR beta_v (isolating value-write dimensionality)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = UniformKDAScalarWVBranch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)
