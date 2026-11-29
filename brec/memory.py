"""
O(1) Tokenizer-Free Conditional Byte Memory Modules (Milestones 5A, 5B, 6A, 6B):
  1. ByteTNGramMemory: Stabilized Residual-Hadamard CP Tensor over causal byte n-grams (n=1..N).
  2. ByteHashMemory: Multi-Head Prime Hash Engram over causal byte n-grams (n=2..N) supporting:
     - Order-scaled prime bucket capacities (zero extra params, half the 6/7-gram collisions)
     - Shared Dual-Gate routing with Core-Conditioned Gate 2 (query=y_core, zero z_skip)
"""
import math
from typing import Dict, Optional, Tuple
import mlx.core as mx
import mlx.nn as nn

from .modules import CausalDepthwiseConv1d


def _conv_weight_module(conv_layer: nn.Module) -> nn.Module:
    return getattr(conv_layer, "conv", conv_layer)


class _EngramContextGate(nn.Module):
    """DeepSeek Engram context-aware gating + zero-initialized causal depthwise conv (k=4)."""

    def __init__(self, d_byte: int, conv_kernel: int = 4):
        super().__init__()
        self.d_byte = d_byte
        self.scale = d_byte ** -0.5
        self.q_norm = nn.RMSNorm(d_byte)
        self.k_norm = nn.RMSNorm(d_byte)
        self.w_k = nn.Linear(d_byte, d_byte, bias=False)
        self.w_v = nn.Linear(d_byte, d_byte, bias=False)
        self.w_v.weight = self.w_v.weight * 0.1

        self.conv_norm = nn.RMSNorm(d_byte)
        self.post_conv = CausalDepthwiseConv1d(d_byte, kernel_size=conv_kernel)
        cm = _conv_weight_module(self.post_conv)
        cm.weight = mx.zeros_like(cm.weight)

    def __call__(self, z: mx.array, m: mx.array, query: Optional[mx.array] = None) -> Tuple[mx.array, mx.array]:
        q = self.q_norm(z if query is None else query)
        k = self.k_norm(self.w_k(m))
        gate_logits = mx.sum(q.astype(mx.float32) * k.astype(mx.float32), axis=-1, keepdims=True) * self.scale
        alpha = mx.sigmoid(gate_logits).astype(z.dtype)  # [B, L, 1]

        v = self.w_v(m) * alpha
        conv_out = self.post_conv(self.conv_norm(v))
        z_out = z + v + nn.silu(conv_out)
        return z_out, alpha.squeeze(-1)


class ByteTNGramMemory(nn.Module):
    """Collision-Free Byte-Level CP-Tensorized Conditional Memory (Byte-TN-gram)."""

    def __init__(self, d_byte: int, max_order: int = 6, rank: int = 768, conv_kernel: int = 4):
        super().__init__()
        self.d_byte = d_byte
        self.max_order = max_order
        self.rank = rank
        self.pad_id = 256
        vocab_pad = 257

        self.factors = [nn.Embedding(vocab_pad, rank) for _ in range(max_order)]
        for k in range(1, max_order):
            self.factors[k].weight = mx.random.normal((vocab_pad, rank)) * 0.05

        self.order_norms = [nn.RMSNorm(rank) for _ in range(max_order)]
        self.order_weights = mx.full((max_order, rank), 1.0 / math.sqrt(float(max_order)))
        self.mem_proj = nn.Linear(rank, d_byte, bias=False)
        self.gate = _EngramContextGate(d_byte, conv_kernel=conv_kernel)

    def lookup(self, byte_ids: mx.array, dtype: mx.Dtype) -> mx.array:
        B, L = byte_ids.shape
        N = self.max_order
        pad = mx.full((B, N - 1), self.pad_id, dtype=mx.int32)
        padded = mx.concatenate([pad, byte_ids.astype(mx.int32)], axis=1)

        ids_0 = padded[:, (N - 1) : (N - 1 + L)]
        p = self.order_norms[0](self.factors[0](ids_0))
        acc = p * self.order_weights[0].astype(p.dtype)

        for k in range(1, N):
            start = (N - 1) - k
            ids_k = padded[:, start : start + L]
            u_k = self.factors[k](ids_k)
            p = self.order_norms[k](p * (mx.array(1.0, dtype=p.dtype) + u_k))
            acc = acc + p * self.order_weights[k].astype(p.dtype)

        return self.mem_proj(acc).astype(dtype)

    def apply_enc_gate(self, z: mx.array, m: mx.array) -> Tuple[mx.array, mx.array]:
        return self.gate(z, m)

    def __call__(self, z: mx.array, byte_ids: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        m = self.lookup(byte_ids, z.dtype)
        z_out, alpha = self.apply_enc_gate(z, m)
        return z_out, {"gate_alpha": alpha, "gate_mean": mx.mean(alpha.astype(mx.float32))}


class ByteHashMemory(nn.Module):
    """
    O(1) Multi-Head Prime Hash Engram over causal byte n-grams (n=2..max_order).
    Supports uniform num_buckets OR order-scaled prime buckets_by_order (length = max_order - 1).
    """

    _PRIMES = (257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317)

    def __init__(
        self,
        d_byte: int,
        max_order: int = 6,
        num_heads: int = 2,
        num_buckets: int = 4093,
        buckets_by_order: Optional[Tuple[int, ...]] = None,
        table_dim: int = 32,
        conv_kernel: int = 4,
        dual_gate: bool = False,
    ):
        super().__init__()
        self.d_byte = d_byte
        self.max_order = max_order
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.table_dim = table_dim
        self.dual_gate = dual_gate
        self.pad_id = 256

        num_orders = max_order - 1  # n = 2..max_order
        if buckets_by_order is not None:
            assert len(buckets_by_order) == num_orders, (
                f"buckets_by_order length ({len(buckets_by_order)}) must equal max_order-1 ({num_orders})"
            )
            self.order_buckets = tuple(int(b) for b in buckets_by_order)
        else:
            self.order_buckets = tuple(int(num_buckets) for _ in range(num_orders))

        total_tables = num_orders * num_heads
        self.tables = []
        for o_idx in range(num_orders):
            P = self.order_buckets[o_idx]
            for _ in range(num_heads):
                tbl = nn.Embedding(P, table_dim)
                tbl.weight = mx.random.normal((P, table_dim)) * 0.05
                self.tables.append(tbl)

        self.mem_proj = nn.Linear(total_tables * table_dim, d_byte, bias=False)
        self.gate = _EngramContextGate(d_byte, conv_kernel=conv_kernel)
        if dual_gate:
            self.dec_gate = _EngramContextGate(d_byte, conv_kernel=conv_kernel)

    def lookup(self, byte_ids: mx.array, dtype: mx.Dtype) -> mx.array:
        B, L = byte_ids.shape
        N = self.max_order
        pad = mx.full((B, N - 1), self.pad_id, dtype=mx.int32)
        padded = mx.concatenate([pad, byte_ids.astype(mx.int32)], axis=1)

        shifts = [padded[:, (N - 1 - k) : (N - 1 - k + L)] for k in range(N)]

        feats = []
        t_idx = 0
        for o_idx, order in enumerate(range(2, N + 1)):
            P = self.order_buckets[o_idx]
            for _ in range(self.num_heads):
                mul = self._PRIMES[t_idx % len(self._PRIMES)]
                seed_off = (t_idx + 1) * 97
                # Overflow-free rolling int32 polynomial hash: max intermediate < 23003*317 + 350 < 7.3e6 << 2^31
                h_val = (shifts[0] + seed_off) % P
                for k in range(1, order):
                    h_val = (h_val * mul + shifts[k] + (k + 1) * 13) % P
                feats.append(self.tables[t_idx](mx.stop_gradient(h_val)))
                t_idx += 1

        concat = mx.concatenate(feats, axis=-1)
        return self.mem_proj(concat).astype(dtype)

    def apply_enc_gate(self, z: mx.array, m: mx.array) -> Tuple[mx.array, mx.array]:
        return self.gate(z, m)

    def apply_dec_gate(
        self, h: mx.array, m: mx.array, query: Optional[mx.array] = None
    ) -> Tuple[mx.array, mx.array]:
        assert self.dual_gate, "apply_dec_gate called when dual_gate=False"
        return self.dec_gate(h, m, query=query)

    def __call__(self, z: mx.array, byte_ids: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        m = self.lookup(byte_ids, z.dtype)
        z_out, alpha = self.apply_enc_gate(z, m)
        return z_out, {"gate_alpha": alpha, "gate_mean": mx.mean(alpha.astype(mx.float32))}
