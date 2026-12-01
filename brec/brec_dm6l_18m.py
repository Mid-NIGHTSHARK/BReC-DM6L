"""
Milestone 47 — Flagship 18M & 50M Scale Presets for BReC-DM6L (brec/brec_dm6l_18m.py):
Combines Milestone 44's fast 6-layer untied Dual-Memory topology with Milestone 45's
zero-decode-penalty Wide-FFN ratio (d_ffn = 3.5 * d_model) and pure power-of-2 Metal widths:
  - BReC-DM6L-18M (~18.67M params):
      d_model=512, n_heads=8, n_kv_heads=4 (d_head=64), d_ffn=1792, 6L (4 SWA-128 + 2 Global-NoPE)
      16B CharHead-8k (id_rank=256, char_hidden=256) + Prelude FG2-GDN+ (6x32=192, 24 KB state)
      8 KB Live KV Cache: 2,381 KB (24% smaller than BReC-v13-18M's 3,120 KB; 3x smaller than 7M B0).
  - BReC-DM6L-50M (~50.1M params, future 1.5-2.0 GB CharHead-16k tier):
      d_model=768, n_heads=12, n_kv_heads=4 (d_head=64), d_ffn=2688, 8L (5 SWA-128 + 3 Global-NoPE)
      or 6L d_model=896, n_heads=14, n_kv_heads=7, d_ffn=3072.
"""
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.fair_hybrid import FairHybridConfig


def make_dm6l_18m_config(seq_len: int = 736) -> FairHybridConfig:
    """Flagship 6-Layer Untied Dual-Memory 18M (~18.67M params, pure power-of-2 d=512, d_head=64)."""
    return FairHybridConfig(
        name="brec-dm6l-18m",
        vocab_size=8192,
        max_token_bytes=16,
        d_char=24,
        char_hidden=256,
        id_rank=256,
        d_model=512,
        n_heads=8,
        n_kv_heads=4,
        d_ffn=1792,
        swa_window=128,
        seq_len=seq_len,
        rope_theta=10000.0,
        mtp_heads=1,
        mtp_weight=0.5,
        use_checkpoint=True,
    )


def build_dm6l_18m_model(vocab_bytes_np: np.ndarray, seq_len: int = 736) -> tuple[BReCDM6LModel, FairHybridConfig]:
    cfg = make_dm6l_18m_config(seq_len=seq_len)
    model = BReCDM6LModel(cfg, vocab_bytes_np, fg2_heads=6, fg2_d_head=32, fg2_chunk_size=32)
    return model, cfg


def build_dm6l_18m_engine(model: BReCDM6LModel, global_cap: int = 4096) -> StaticBReCDM6LEngine:
    return StaticBReCDM6LEngine(model, global_cap=global_cap)
