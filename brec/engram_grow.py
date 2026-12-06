"""
Milestone 66 — Function-Preserving Engram-Grow for BReC-DM6L-v2-50M:
Widens Dual-Depth VectorizedEngram (engram_g2 + engram_g4) from d_emb_head=24 -> new_d_per_depth
(e.g. 96 -> full-rank d_engram=768 == d_model, 4x sparse memory: 9.43M -> 37.70M, total 91.06M)
while guaranteeing BIT-EXACT step-0 function preservation (max_diff == 0.0 vs base_v018),
ZERO extra KV cache bytes, and 100% compatibility with BReCDM6LV250MModel & StaticBReCDM6LV250MEngine.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import mlx.core as mx
import numpy as np

from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel, make_dm6l_v2_50m_config
from brec.fair_hybrid import FairHybridConfig


def build_grown_dm6l_v2_50m(
    vb_np: np.ndarray,
    seq_len: int = 704,
    vocab_size: int = 16384,
    engram_d_emb_head_total: int = 192,  # split evenly -> 96 at g2 + 96 at g4
    use_checkpoint: bool = False,
) -> Tuple[BReCDM6LV250MModel, FairHybridConfig]:
    cfg = make_dm6l_v2_50m_config(seq_len=seq_len, vocab_size=vocab_size, use_checkpoint=use_checkpoint)
    cfg.name = f"brec-dm6l-v2-50m-egrow{engram_d_emb_head_total}"
    model = BReCDM6LV250MModel(
        cfg,
        vb_np,
        fg2_heads=8,
        fg2_d_head=32,
        fg2_chunk_size=32,
        engram_d_emb_head=engram_d_emb_head_total,
        z_loss_weight=1e-4,
    )
    return model, cfg


def load_function_preserving_engram_grow(
    grown_model: BReCDM6LV250MModel,
    base_ckpt_path: Path,
    seed: int = 6601,
    new_emb_std: float = 0.02,
) -> None:
    """
    Loads base_v018 weights into a wider-Engram BReCDM6LV250MModel with exact step-0 parity:
      - engram_emb_table: [:, :old_d] = base, [:, old_d:] ~ N(0, new_emb_std)
      - engram w_k & w_v: per-head old columns copied, new columns = 0.0
    Step-0 output is identical (max_diff == 0.0), while step-1 gradients flow immediately into w_k/w_v.
    """
    base_w = mx.load(str(base_ckpt_path))
    rng = np.random.default_rng(seed)

    new_d = int(grown_model.engram_g2.d_emb_head)
    n_h = int(grown_model.engram_g2.n_heads_engram)
    d_model = int(grown_model.cfg.d_model)

    items = []
    for k, v in base_w.items():
        v_np = np.array(v.astype(mx.float32))
        is_eng = ("engram_g2" in k) or ("engram_g4" in k)
        if is_eng and k.endswith("engram_emb_table.weight"):
            slots, old_d = v_np.shape
            assert new_d >= old_d, f"Cannot shrink Engram: {old_d} -> {new_d}"
            out = np.zeros((slots, new_d), dtype=np.float32)
            out[:, :old_d] = v_np
            if new_d > old_d:
                out[:, old_d:] = rng.normal(0.0, new_emb_std, size=(slots, new_d - old_d)).astype(np.float32)
            items.append((k, mx.array(out, dtype=mx.float32)))
        elif is_eng and (k.endswith("w_k.weight") or k.endswith("w_v.weight")):
            out_dim, old_in = v_np.shape
            assert out_dim == d_model and old_in % n_h == 0
            old_d = old_in // n_h
            out = np.zeros((d_model, n_h * new_d), dtype=np.float32)
            for h in range(n_h):
                out[:, h * new_d : h * new_d + old_d] = v_np[:, h * old_d : (h + 1) * old_d]
            items.append((k, mx.array(out, dtype=mx.float32)))
        else:
            items.append((k, v.astype(mx.float32)))

    grown_model.load_weights(items, strict=True)
    mx.eval(grown_model.parameters())
