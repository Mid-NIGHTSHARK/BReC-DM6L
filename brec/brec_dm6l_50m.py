"""
Milestone 50 — Flagship 50M Production Blueprint (brec/brec_dm6l_50m.py):
Selected from Milestone 49 Part C M4 Max hardware preflight (winner across RAM, speed, KV, & decode):
  - BReC-DM6L-50M (~50.61M params):
      * 16B Full-Rank Compositional CharHead-16k (mc16k_v1 digit-atomic, id_rank=384, char_hidden=384)
      * 6 Unique Untied Dual-Memory Layers (4x SWA-128 RoPE + 2x Depth-2 Global-NoPE SSMax-Sink)
      * Pure Power-of-2 Metal Geometry: d_model=768, n_heads=12, n_kv_heads=4 (d_head=64), d_ffn=3584
      * Prelude FG2-GDN+ (8 heads x 32 = 256, 32 KB FP32 associative state)
      * Uncheckpointed AMP v2 fits in 3.60 GB RAM on M4 Max -> ~34-36K B/s, 2,407 KB 8K KV, 928 tok/s decode.
"""
from typing import Tuple

import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.fair_hybrid import FairHybridConfig


def make_dm6l_50m_config(seq_len: int = 672, vocab_size: int = 16384, use_checkpoint: bool = False) -> FairHybridConfig:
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


def build_dm6l_50m_model(
    vocab_bytes_np: np.ndarray,
    seq_len: int = 672,
    vocab_size: int = 16384,
    use_checkpoint: bool = False,
) -> Tuple[BReCDM6LModel, FairHybridConfig]:
    cfg = make_dm6l_50m_config(seq_len=seq_len, vocab_size=vocab_size, use_checkpoint=use_checkpoint)
    model = BReCDM6LModel(cfg, vocab_bytes_np, fg2_heads=8, fg2_d_head=32, fg2_chunk_size=32)
    return model, cfg


def build_dm6l_50m_engine(model: BReCDM6LModel, global_cap: int = 4096) -> StaticBReCDM6LEngine:
    return StaticBReCDM6LEngine(model, global_cap=global_cap)
