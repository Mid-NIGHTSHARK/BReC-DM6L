"""
BReC-v15 Production Architecture (Dual-Memory PARCAE + Zero-6D Uniform KDA-FG2 + StaticBReCV15Engine):
  Promoted from 19 isolated Track A ablations (Milestones 33-39):
    1. Dual-Memory Synergy (Upgraded Associative Pillar):
       - Pillar 1 (Associative State): Zero-6D Midpoint-Shifted 4-D Factored C=16 KDA-FG2 with
         channel-wise key decay D_t = Diag(alpha_t) (log_a in [-3.5, -1e-5], uniform 0.88 init),
         collinear scalar erase beta_k in (0,1) (provably non-expansive ||M_t||_2 <= 1 per
         arXiv:2611.34051), and 4-dim scalar value write beta_v.
       - Pillar 2 (Exact Verbatim Recall): Depth-2 Global-NoPE + Hoisted SSMax + 1 Attention Sink.
    2. Contractive Channel-Gated PARCAE Recurrence (1/R scaling, 1-D AMP-safe scalars).
    3. Full BReC backbone: 16B Full-Rank CharHead-8k/16k, Canon-k4, V0 Value Residuals, Soft-MTP.
    4. StaticBReCV15Engine: Compiled sync-free Fused R=2 & Fused R=3 Metal decode kernels with
       exact O(1) channel-wise key-decay recurrent step_one (<1e-5 cross-chunk parity, 16 KB state @ 7M).
"""
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model, StaticBReCV14Engine
from brec.morphloop_v13_1 import MorphLoopV131Model, assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v15_r5_lab import UniformKDAScalarWVBranch


def make_v15_7m_config(seq_len: int = 736) -> MorphLoopV14Config:
    return MorphLoopV14Config(
        name="brec-v15-7m",
        fg2_heads=4,
        fg2_d_head=32,
        fg2_chunk_size=16,
        seq_len=seq_len,
    )


def make_v15_18m_config(seq_len: int = 736) -> MorphLoopV14Config:
    return MorphLoopV14Config(
        name="brec-v15-18m",
        char_hidden=320,
        id_rank=320,
        d_model=640,
        n_heads=10,
        n_kv_heads=5,       # 2:1 GQA, optimal d_head=64, 320-dim Global-NoPE KV
        d_ffn=1920,
        fg2_heads=6,        # 192-dim KDA state (24 KB FP32 state)
        fg2_d_head=32,
        fg2_chunk_size=16,
        seq_len=seq_len,
    )


def make_v15_50m_config(seq_len: int = 736, vocab_size: int = 16384) -> MorphLoopV14Config:
    return MorphLoopV14Config(
        name="brec-v15-50m",
        vocab_size=vocab_size,
        char_hidden=512,
        id_rank=512,
        d_model=1024,
        n_heads=16,
        n_kv_heads=8,       # 2:1 GQA, optimal d_head=64, 512-dim Global-NoPE KV
        d_ffn=2944,         # Exact ~50M total parameter budget
        fg2_heads=8,        # 256-dim KDA state (32 KB FP32 state)
        fg2_d_head=32,
        fg2_chunk_size=16,
        seq_len=seq_len,
    )


class KDAScalarWVBranchV15(UniformKDAScalarWVBranch):
    """Production Zero-6D C=16 KDA-FG2 + Scalar beta_v with exact O(1) single-token recurrent step_one."""

    def step_one(self, x_t: mx.array, S: mx.array) -> Tuple[mx.array, mx.array]:
        """Exact O(1) decode update: x_t (1,1,D), S (1,H,d,d) FP32 -> (y_t, S_new)."""
        h = self.norm(x_t)
        H, d = self.n_heads, self.d_head
        q = self.q_proj(h).reshape(1, H, d).astype(mx.float32)
        k = self.k_proj(h).reshape(1, H, d).astype(mx.float32)
        v = self.v_proj(h).reshape(1, H, d).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(1, H, d).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -4.0, 2.5))[None, :, :]
        alpha = mx.exp(mx.clip(-a_scale * nn.softplus(a_raw), -3.5, -1e-5))  # (1, H, d)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).reshape(1, H, 1).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(1, H, 1).astype(mx.float32))

        S_bar = S * alpha[:, :, None, :]
        r_t = mx.sum(S_bar * k[:, :, None, :], axis=-1)
        u_t = beta_v * v - beta_k * r_t
        S_new = S_bar + u_t[:, :, :, None] * k[:, :, None, :]
        o_t = mx.sum(S_new * q[:, :, None, :], axis=-1).reshape(1, 1, H * d)
        y_t = x_t + self.o_proj(self.out_norm(o_t.astype(x_t.dtype)))
        return y_t, S_new


class BReCV15Model(BReCV14Model):
    """Production BReC-v15: Dual-Memory (Zero-6D KDA-FG2 + Depth-2 Global-NoPE) + PARCAE."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        MorphLoopV131Model.__init__(self, cfg, vocab_bytes_np)
        self.fg2_branch = KDAScalarWVBranchV15(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=cfg.fg2_chunk_size
        )
        assert_no_zero_dim_params(self)


class StaticBReCV15Engine(StaticBReCV14Engine):
    """Compiled Sync-Free Fused R=2 & Fused R=3 Metal Inference Engine for Production BReC-v15."""

    def __init__(self, model: BReCV15Model, global_cap: int = 1024):
        super().__init__(model, global_cap=global_cap)
