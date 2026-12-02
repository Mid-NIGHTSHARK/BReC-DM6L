"""
Milestone 50 — Stabilized Flagship 50M Production Blueprint (brec/brec_dm6l_50m.py):
  - BReC-DM6L-50M (~50.61M params):
      * 16B Full-Rank Compositional CharHead-16k (mc16k_v1 digit-atomic, id_rank=384, char_hidden=384)
      * 6 Unique Untied Dual-Memory Layers (4x SWA-128 RoPE + 2x Depth-2 Global-NoPE SSMax-Sink)
      * Pure Power-of-2 Metal Geometry: d_model=768, n_heads=12, n_kv_heads=4 (d_head=64), d_ffn=3584
      * Prelude FG2-GDN+ (8 heads x 32 = 256, 32 KB FP32 associative state)
  - 50M Stability Upgrades (M50B-Fix, zero inference/KV cost):
      1. Bounded char_alpha = 2.0 * sigmoid(char_alpha_logit) in (0, 2.0) (prevents 16k-vocab
         logit-temperature runaway where unbounded char_alpha climbed 1.0 -> 6.88 -> NaN).
      2. Auxiliary Logit Z-Loss (1e-4 * mean(logsumexp(ntp_logits)^2)) during training only
         (stabilizes BF16 tied LM head without modifying eval BPB or StaticBReCDM6LEngine).
"""
import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.fair_hybrid import FairHybridConfig
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def make_dm6l_50m_config(seq_len: int = 704, vocab_size: int = 16384, use_checkpoint: bool = False) -> FairHybridConfig:
    """Flagship 6-Layer Untied Dual-Memory 50M (~50.61M params, d=768, 12h/4kv, d_head=64, d_ffn=3584)."""
    return FairHybridConfig(
        name="brec-dm6l-50m",
        vocab_size=vocab_size,
        max_token_bytes=16,
        d_char=24,
        char_hidden=384,
        id_rank=384,
        d_model=768,
        n_heads=12,
        n_kv_heads=4,
        d_ffn=3584,
        swa_window=128,
        seq_len=seq_len,
        rope_theta=10000.0,
        mtp_heads=1,
        mtp_weight=0.5,
        use_checkpoint=use_checkpoint,
    )


class BReCDM6L50MModel(BReCDM6LModel):
    """BReC-DM6L-50M with bounded char_alpha in (0, 2.0) and training-only auxiliary logit Z-loss."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 8,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        z_loss_weight: float = 1e-4,
    ):
        super().__init__(cfg, vocab_bytes_np, fg2_heads=fg2_heads, fg2_d_head=fg2_d_head, fg2_chunk_size=fg2_chunk_size)
        # Replace unbounded char_alpha with 1-D AMP-safe logit -> 2.0 * sigmoid(0.0) == 1.000 at Step 0
        if "char_alpha" in self:
            del self["char_alpha"]
        self.char_alpha_logit = mx.zeros((1,), dtype=mx.float32)
        self.z_loss_weight = float(z_loss_weight)
        assert_no_zero_dim_params(self)

    def effective_char_alpha(self) -> mx.array:
        return 2.0 * mx.sigmoid(self.char_alpha_logit.astype(mx.float32))

    def compute_effective_embeddings(self, zero_char: bool = False, zero_eid: bool = False) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        if zero_eid:
            e_id = mx.zeros_like(e_id)
        if zero_char:
            return e_id
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        ca = self.effective_char_alpha().astype(c.dtype)
        e_char = self.char_up(nn.silu(self.char_down(c))) * ca
        return e_id + e_char

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(token_ids, use_checkpoint=use_checkpoint)
        targets = token_ids[:, 1:]
        ntp_logits = h[:, :-1, :] @ e_eff.T
        ce_ntp = nn.losses.cross_entropy(ntp_logits, targets, reduction="none").astype(mx.float32)
        nll_sum = mx.sum(ce_ntp)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        if include_mtp and self.z_loss_weight > 0.0:
            lse = mx.logsumexp(ntp_logits, axis=-1).astype(mx.float32)
            total_loss = total_loss + self.z_loss_weight * mx.mean(lse * lse)

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    h_k = head(h[:, :-shift, :])
                    ce_k = nn.losses.cross_entropy(h_k @ e_eff.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k
        return total_loss, exact_bpb, n_bytes


def build_dm6l_50m_model(
    vocab_bytes_np: np.ndarray,
    seq_len: int = 704,
    vocab_size: int = 16384,
    use_checkpoint: bool = False,
) -> Tuple[BReCDM6L50MModel, FairHybridConfig]:
    cfg = make_dm6l_50m_config(seq_len=seq_len, vocab_size=vocab_size, use_checkpoint=use_checkpoint)
    model = BReCDM6L50MModel(cfg, vocab_bytes_np, fg2_heads=8, fg2_d_head=32, fg2_chunk_size=32, z_loss_weight=1e-4)
    return model, cfg


def build_dm6l_50m_engine(model: BReCDM6LModel, global_cap: int = 4096) -> StaticBReCDM6LEngine:
    return StaticBReCDM6LEngine(model, global_cap=global_cap)
