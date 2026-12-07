"""Milestone 72 — Unit, Analytic Gradient, Sparsity, Canonicalization & Engine Parity Tests for BReC-DM6L-v3."""
from pathlib import Path
import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from brec.brec_dm6l_v3 import (
    BReCDM6LV3Model,
    StaticBReCDM6LV3Engine,
    build_canonical_vocab_map,
    entmax15_last_axis,
)
from brec.fair_hybrid import FairHybridConfig


def test_1_entmax15_simplex_exact_zeros_and_analytic_vjp():
    rng = np.random.default_rng(72)
    z_np = rng.normal(0.0, 1.8, size=(4, 16)).astype(np.float32)
    z_np[:, 10:] -= 8.0  # irrelevant filler tokens must receive exact 0.0 probability
    w_np = rng.normal(0.0, 1.0, size=(4, 16)).astype(np.float32)

    z = mx.array(z_np)
    w = mx.array(w_np)
    p = entmax15_last_axis(z)
    mx.eval(p)
    p_np = np.array(p)

    # 1. Exact simplex & exact zeros on low-scoring filler
    assert np.all(p_np >= 0.0)
    assert np.allclose(p_np.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all(p_np[:, 10:] == 0.0), f"Expected exact zeros on filler, got {p_np[:, 10:]}"

    # 2. Analytic VJP vs central finite differences
    def loss_fn(zin):
        return mx.sum(entmax15_last_axis(zin) * w)

    g_analytic = np.array(mx.grad(loss_fn)(z))
    eps = 1e-3
    g_fd = np.zeros_like(z_np)
    for i in range(4):
        for j in range(16):
            zp = z_np.copy(); zp[i, j] += eps
            zm = z_np.copy(); zm[i, j] -= eps
            lp = float(np.sum(np.array(entmax15_last_axis(mx.array(zp))) * w_np))
            lm = float(np.sum(np.array(entmax15_last_axis(mx.array(zm))) * w_np))
            g_fd[i, j] = (lp - lm) / (2.0 * eps)

    max_err = float(np.max(np.abs(g_analytic - g_fd)))
    print(f"\n  [entmax15 VJP] max_abs_err={max_err:.6e}")
    assert max_err < 2e-4


def test_2_canonical_engram_equivalence():
    tok_path = Path("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    tok = Tokenizer.from_file(str(tok_path))
    lut = build_canonical_vocab_map(tok)
    n_unique = int(len(np.unique(lut)))
    print(f"\n  [CanonEngram] 16,384 tokens compressed -> {n_unique} canonical classes ({100*(1 - n_unique/16384):.1f}% slot sharing)")
    assert n_unique < 15000

    # Verify morphological/whitespace variants map to identical canonical IDs
    variants = ["Python", " python", "PYTHON", "python"]
    tids = [tok.encode(v).ids[0] for v in variants if len(tok.encode(v).ids) == 1]
    assert len(tids) >= 2 and len({int(lut[t]) for t in tids}) == 1


def test_3_v3_prefill_vs_decode_one_exact_parity():
    vb = np.random.default_rng(720).integers(0, 256, size=(256, 16), dtype=np.int32)
    lut = np.arange(256, dtype=np.uint32) % 180
    cfg = FairHybridConfig(
        name="tiny-v3-test", vocab_size=256, max_token_bytes=16, d_char=8, char_hidden=32,
        id_rank=32, d_model=64, n_heads=4, n_kv_heads=2, d_ffn=128, swa_window=16, seq_len=32, use_checkpoint=False,
    )
    for use_ce, use_ae in [(True, False), (False, True), (True, True)]:
        m = BReCDM6LV3Model(cfg, vb, canon_lut_np=lut, use_canon_engram=use_ce, use_asentmax=use_ae, engram_d_emb_head=8)
        mx.eval(m.parameters())
        ids = mx.array([[3, 19, 42, 7, 88, 12, 55, 91, 4, 33]], dtype=mx.int32)
        full_l = np.array(m(ids).astype(mx.float32))[0]

        eng = StaticBReCDM6LV3Engine(m, global_cap=64)
        p_l, st = eng.prefill(ids[:, :6])
        steps = [np.array(p_l[0, -1].astype(mx.float32))]
        for t in range(6, 9):
            steps.append(np.array(eng.decode_one(int(ids[0, t].item()), st).astype(mx.float32)))
        diff = float(np.max(np.abs(np.stack(steps, axis=0) - full_l[5:9])))
        print(f"  [V3 StaticEngine canon={use_ce} entmax={use_ae}] max_abs_diff={diff:.6e} | 8K_KV={eng.live_kv_fp16_kb(8192)} KB")
        assert diff < 1e-4
