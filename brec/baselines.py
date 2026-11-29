from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .loss import soft_mtp_loss
from .modules import CoreTransformerBlock, _neg_inf


class TokenMTPHead(nn.Module):
    """Lightweight Soft-MTP future-token head for 100% objective-fair Dense BPE baselines."""

    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.RMSNorm(d_model)

    def __call__(self, h: mx.array) -> mx.array:
        return self.out_norm(h + self.fc2(nn.silu(self.fc1(self.norm(h)))))


@dataclass
class DenseConfig:
    name: str = "base-fair-20m"
    vocab_size: int = 16384
    seq_len: int = 672  # 672 * 3.0505 ~= 2050 raw UTF-8 bytes (exact context parity with BReC)
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_dims: int = 1024
    rope_base: float = 10000.0
    mtp_heads: int = 0
    mtp_weight: float = 0.5


def get_dense_config(preset: str) -> DenseConfig:
    """
    Strong Llama-style BPE baselines (RoPE + GQA + SwiGLU + tied vocab).
    'base-fair-*' presets add context parity (seq_len=672 ~= 2050 bytes) AND Soft-MTP (K=1).
    """
    preset = preset.lower()
    if preset == "base-tiny":
        return DenseConfig(
            name="base-tiny",
            vocab_size=2048,
            seq_len=64,
            d_model=256,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            ffn_dims=688,
            mtp_heads=0,
        )
    if preset == "base-fair-20m":
        # ~19.2M params: exact parameter, context-length, AND Soft-MTP parity with BReC-v4.1-20M
        return DenseConfig(
            name="base-fair-20m",
            vocab_size=16384,
            seq_len=672,
            d_model=384,
            n_layers=8,
            n_heads=6,
            n_kv_heads=2,
            ffn_dims=1024,
            mtp_heads=1,
            mtp_weight=0.5,
        )
    if preset == "base-fair-36m":
        # ~37.1M params: ~2x larger dense upper bound with context parity AND Soft-MTP
        return DenseConfig(
            name="base-fair-36m",
            vocab_size=16384,
            seq_len=672,
            d_model=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            ffn_dims=1408,
            mtp_heads=1,
            mtp_weight=0.5,
        )
    if preset == "base-param-36m":
        return DenseConfig(
            name="base-param-36m",
            vocab_size=16384,
            seq_len=512,
            d_model=512,
            n_layers=10,
            n_heads=8,
            n_kv_heads=2,
            ffn_dims=1408,
            mtp_heads=0,
        )
    if preset == "base-flop-85m":
        return DenseConfig(
            name="base-flop-85m",
            vocab_size=16384,
            seq_len=512,
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=3,
            ffn_dims=2048,
            mtp_heads=0,
        )
    if preset == "base-param-76m":
        return DenseConfig(
            name="base-param-76m",
            vocab_size=16384,
            seq_len=672,
            d_model=768,
            n_layers=10,
            n_heads=12,
            n_kv_heads=3,
            ffn_dims=2048,
            mtp_heads=1,
            mtp_weight=0.5,
        )
    if preset == "base-flop-180m":
        return DenseConfig(
            name="base-flop-180m",
            vocab_size=16384,
            seq_len=672,
            d_model=1024,
            n_layers=15,
            n_heads=16,
            n_kv_heads=4,
            ffn_dims=2816,
            mtp_heads=1,
            mtp_weight=0.5,
        )
    raise ValueError(
        f"Unknown dense preset '{preset}'. Choose from: "
        "base-tiny, base-fair-20m, base-fair-36m, base-param-36m, base-flop-85m, base-param-76m, base-flop-180m."
    )


class DenseBPEModel(nn.Module):
    """Standard Llama-style dense BPE Transformer with optional Soft-MTP objective parity."""

    def __init__(self, cfg: DenseConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = [
            CoreTransformerBlock(
                cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.ffn_dims, cfg.rope_base
            )
            for _ in range(cfg.n_layers)
        ]
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [TokenMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]

    def _causal_mask(self, T: int, dtype: mx.Dtype) -> mx.array:
        allowed = mx.arange(T)[:, None] >= mx.arange(T)[None, :]
        return mx.where(allowed, mx.array(0.0, dtype=dtype), _neg_inf(dtype))[None, None, :, :]

    def forward_hidden(self, token_ids: mx.array) -> Tuple[mx.array, List[mx.array]]:
        _, T = token_ids.shape
        h = self.tok_emb(token_ids)
        mask = self._causal_mask(T, h.dtype)
        for layer in self.layers:
            h, _ = layer(h, mask=mask)
        ntp_h = self.final_norm(h)
        mtp_hs = [head(h) for head in self.mtp_heads]
        return ntp_h, mtp_hs

    def __call__(self, token_ids: mx.array) -> mx.array:
        ntp_h, _ = self.forward_hidden(token_ids)
        return ntp_h @ self.tok_emb.weight.T

    def compute_loss(
        self,
        token_ids: mx.array,
        bytes_per_token: float = 4.0,
        is_soft_mtp: bool = True,
    ) -> Tuple[mx.array, Dict[str, mx.array]]:
        ntp_h, mtp_hs = self.forward_hidden(token_ids[:, :-1])
        targets = token_ids[:, 1:]
        lm_loss, lm_metrics = soft_mtp_loss(
            ntp_h,
            mtp_hs,
            self.tok_emb.weight,
            targets,
            mtp_weight=self.cfg.mtp_weight,
            is_soft=is_soft_mtp,
        )
        # Always measure BPB on next-token CE (identical to BReCModel)
        bpb = lm_metrics["ntp_loss"] / (bytes_per_token * math.log(2.0))
        metrics = {
            "total_loss": lm_loss,
            "ntp_loss": lm_metrics["ntp_loss"],
            "mtp_loss": lm_metrics["mtp_loss"],
            "bpb": bpb,
        }
        return lm_loss, metrics

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        emb = self.tok_emb.weight.size
        return {"total": total, "embedding": emb, "non_embedding": total - emb}

    def estimate_active_params_per_byte(self, bytes_per_token: float = 4.0) -> float:
        counts = self.count_parameters()
        return counts["total"] / bytes_per_token
