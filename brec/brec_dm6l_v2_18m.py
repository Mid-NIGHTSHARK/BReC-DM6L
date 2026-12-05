"""
Milestone 59 — Flagship 18M Scale-Up of BReC-DM6L-v2 (brec/brec_dm6l_v2_18m.py):
Scales our locked M58-A (`v0.17.0-dm6l-v2`) architecture to the exact 18M active backbone:
  - Backbone: 6L Untied Dual-Memory (d=512, 8h/4kv, d_head=64, d_ffn=1792, 4x SWA-128 + 2x Global-NoPE SSMax-Sink)
  - Associative Core: FG2-GDN2-Neg (6 heads x 32 = 192, decoupled erase b_t in (0,2) + write w_t in (0,1), scalar decay)
  - Conditional Memory: after_global2 single-table VectorizedEngram (d_emb_head=32 -> d_engram=256, ~6.28M sparse AdamWD)
  - Total Params: ~25.39M (~19.1M active, 16.52M NorMuon) | Uncheckpointed AMP v2: 2.57 GB RAM, ~2,255 KB 8K KV.
"""
from typing import Tuple

import numpy as np

from brec.brec_dm6l_18m import make_dm6l_18m_config
from brec.brec_dm6l_m58 import BReCDM6LM58Model, StaticBReCDM6LM58Engine
from brec.fair_hybrid import FairHybridConfig


def make_dm6l_v2_18m_config(seq_len: int = 736, use_checkpoint: bool = False) -> FairHybridConfig:
    cfg = make_dm6l_18m_config(seq_len=seq_len)
    cfg.name = "brec-dm6l-v2-18m"
    cfg.use_checkpoint = bool(use_checkpoint)
    return cfg


def build_dm6l_v2_18m_model(
    vocab_bytes_np: np.ndarray,
    seq_len: int = 736,
    use_checkpoint: bool = False,
) -> Tuple[BReCDM6LM58Model, FairHybridConfig]:
    cfg = make_dm6l_v2_18m_config(seq_len=seq_len, use_checkpoint=use_checkpoint)
    model = BReCDM6LM58Model(
        cfg,
        vocab_bytes_np,
        use_moe_ffn=False,
        fg2_heads=6,
        fg2_d_head=32,
        fg2_chunk_size=32,
        engram_d_emb_head=32,
    )
    return model, cfg


def build_dm6l_v2_18m_engine(model: BReCDM6LM58Model, global_cap: int = 4096) -> StaticBReCDM6LM58Engine:
    return StaticBReCDM6LM58Engine(model, global_cap=global_cap)
