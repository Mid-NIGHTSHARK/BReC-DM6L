"""
Milestone 61 — Stabilized Flagship 50M-v2 Production Blueprint (brec/brec_dm6l_v2_50m.py):
Combines every verified breakthrough from Milestones 50-60:
  - Backbone: 6L Untied Dual-Memory (d=768, 12h/4kv, d_head=64, d_ffn=3584, CharHead-16k mc16k_v1)
  - Associative Core: 1-token sharp FG2-GDN2-Neg (8x32, decoupled erase b_t in (0,2) + write w_t in (0,1), scalar decay)
  - Conditional Memory: Dual-Depth single-table VectorizedEngram at after_global2 + after_global4 (24+24 -> 192 dim each)
  - 50M Stability Guardrails:
      1. Bounded char_alpha = 2.0 * sigmoid(char_alpha_logit) in (0, 2.0) (prevents 16k-vocab logit runaway).
      2. Training-only Auxiliary Logit Z-Loss (1e-4 * mean(logsumexp(ntp_logits)^2)).
  - Budget: ~61.02M total / ~51.59M active | 3.92 GB Peak RAM (no_ckpt) | ~2,240 KB 8K KV (~6.4x smaller than 18M B0).
"""
import math
from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_dm6l_50m import make_dm6l_50m_config
from brec.brec_dm6l_m60 import BReCDM6LM60Model, StaticBReCDM6LM60Engine
from brec.fair_hybrid import FairHybridConfig
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def make_dm6l_v2_50m_config(seq_len: int = 704, vocab_size: int = 16384, use_checkpoint: bool = False) -> FairHybridConfig:
    cfg = make_dm6l_50m_config(seq_len=seq_len, vocab_size=vocab_size, use_checkpoint=use_checkpoint)
    cfg.name = "brec-dm6l-v2-50m"
    return cfg


class BReCDM6LV250MModel(BReCDM6LM60Model):
    """BReC-DM6L-v2-50M with Dual-Depth Engram (g2+g4), bounded char_alpha in (0,2), and training-only Z-loss."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        fg2_heads: int = 8,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        engram_d_emb_head: int = 48,  # split evenly -> 24 per head at g2 + 24 per head at g4
        engram_bigram_sizes=None,
        engram_trigram_sizes=None,
        z_loss_weight: float = 1e-4,
    ):
        super().__init__(
            cfg,
            vocab_bytes_np,
            use_fg2_shortconv=False,
            use_dual_engram=True,
            fg2_heads=fg2_heads,
            fg2_d_head=fg2_d_head,
            fg2_chunk_size=fg2_chunk_size,
            engram_d_emb_head=engram_d_emb_head,
            engram_bigram_sizes=engram_bigram_sizes,
            engram_trigram_sizes=engram_trigram_sizes,
        )
        if "char_alpha" in self:
            del self["char_alpha"]
        self.char_alpha_logit = mx.zeros((1,), dtype=mx.float32)  # 2*sigmoid(0) == 1.000 at step 0; "logit" -> AdamNoWD
        self.z_loss_weight = float(z_loss_weight)
        assert_no_zero_dim_params(self)

    def effective_char_alpha(self) -> mx.array:
        return 2.0 * mx.sigmoid(self.char_alpha_logit.astype(mx.float32))

    def compute_effective_embeddings(self) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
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


def build_dm6l_v2_50m_model(
    vocab_bytes_np: np.ndarray,
    seq_len: int = 704,
    vocab_size: int = 16384,
    use_checkpoint: bool = False,
) -> Tuple[BReCDM6LV250MModel, FairHybridConfig]:
    cfg = make_dm6l_v2_50m_config(seq_len=seq_len, vocab_size=vocab_size, use_checkpoint=use_checkpoint)
    model = BReCDM6LV250MModel(
        cfg,
        vocab_bytes_np,
        fg2_heads=8,
        fg2_d_head=32,
        fg2_chunk_size=32,
        engram_d_emb_head=48,
        z_loss_weight=1e-4,
    )
    return model, cfg


def build_dm6l_v2_50m_engine(model: BReCDM6LV250MModel, global_cap: int = 4096) -> StaticBReCDM6LM60Engine:
    return StaticBReCDM6LM60Engine(model, global_cap=global_cap)
