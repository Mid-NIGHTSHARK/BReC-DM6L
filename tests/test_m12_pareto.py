from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.pareto_m12 import (
    DenseB0MuonRef,
    DenseB0RefConfig,
    MorphCharTinyConfig,
    MorphCharV4TinyModel,
)
from scripts.run_m12_pareto import build_muon_trainer


def _build_toy_tok():
    corpus = (
        "The history of science shows that experimental results matter.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_exact_param_budgets_for_both_pareto_models():
    print("\n=== M12 TEST 1: Exact Param Budgets (MorphChar-v4-7M = 6.74M | B0-Muon = 19.03M) ===")
    mx.random.seed(7)
    cfg_t = MorphCharTinyConfig()
    vb = np.random.randint(32, 122, size=(cfg_t.vocab_size, cfg_t.max_token_bytes), dtype=np.int32)
    m_t = MorphCharV4TinyModel(cfg_t, vb)
    mx.eval(m_t.parameters())
    pt = m_t.count_parameters()

    cfg_b = DenseB0RefConfig()
    m_b = DenseB0MuonRef(cfg_b)
    mx.eval(m_b.parameters())
    pb = m_b.count_parameters()

    print(f"  MorphChar-v4-7M: total={pt['total']/1e6:.2f}M (char_head={pt['char_head']/1e6:.2f}M | core={pt['core']/1e6:.2f}M | mtp={pt['mtp']/1e6:.2f}M)")
    print(f"  DenseB0MuonRef : total={pb['total']/1e6:.2f}M (emb={pb['embedding']/1e6:.2f}M | core={pb['core']/1e6:.2f}M | mtp={pb['mtp']/1e6:.2f}M)")
    assert 6.5 <= pt["total"] / 1e6 <= 7.0
    assert 18.8 <= pb["total"] / 1e6 <= 19.3


def test_2_strict_causality_both_models():
    print("\n=== M12 TEST 2: Strict Causality (0.00e+00) for MorphChar-v4-7M & DenseB0MuonRef ===")
    mx.random.seed(8)
    cfg_t = MorphCharTinyConfig(vocab_size=256)
    m_t = MorphCharV4TinyModel(cfg_t, np.random.randint(32, 122, size=(256, 12), dtype=np.int32))
    cfg_b = DenseB0RefConfig(vocab_size=256)
    m_b = DenseB0MuonRef(cfg_b)
    mx.eval(m_t.parameters(), m_b.parameters())

    x1 = mx.random.randint(0, 256, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, 256, (2, 16), dtype=mx.int32)], axis=1)
    for name, m in [("MorphChar-v4-7M", m_t), ("DenseB0MuonRef", m_b)]:
        y1 = m(x1)
        y2 = m(x2)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
        print(f"  {name:18s} | causality_leak = {leak:.2e}")
        assert leak < 1e-5


def test_3_folded_embedding_and_speculative_parity_tiny():
    print("\n=== M12 TEST 3: MorphChar-v4-7M Folded E_eff & 1-Pass Lossless Speculative Parity ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphCharTinyConfig(vocab_size=tok.get_vocab_size(), n_layers=4)
    m = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m.parameters())

    x = mx.array(tok.encode("def fibonacci(n):\n    if").ids, dtype=mx.int32)[None, :]
    y_live = m(x)
    y_fold = m(x, e_eff=m.compute_effective_embeddings())
    mx.eval(y_live, y_fold)
    diff = float(mx.max(mx.abs(y_live - y_fold)).item())

    txt_g, st_g = m.generate("def fibonacci(n):\n    if", tok, max_new_bytes=40, temperature=0.0, use_speculative=False)
    txt_s, st_s = m.generate("def fibonacci(n):\n    if", tok, max_new_bytes=40, temperature=0.0, use_speculative=True)
    print(f"  folded_diff={diff:.2e} | greedy==speculative: {txt_g == txt_s} | passes={st_g['passes']}->{st_s['passes']}")
    assert diff < 1e-6 and txt_g == txt_s


def test_4_compiled_muon_trains_both_models_cleanly():
    print("\n=== M12 TEST 4: Compiled Muon+AdamW Trains Both MorphChar-v4-7M & DenseB0MuonRef ===")
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    for name, m in [
        ("MorphChar-v4-7M", MorphCharV4TinyModel(MorphCharTinyConfig(vocab_size=tok.get_vocab_size(), n_layers=4), vb)),
        ("DenseB0MuonRef", DenseB0MuonRef(DenseB0RefConfig(vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=512))),
    ]:
        mx.random.seed(13)
        mx.eval(m.parameters())
        opt, c_grad, c_apply = build_muon_trainer(m, lens_mx, peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3)
        lrs, bpbs = [], []
        for _ in range(6):
            l0, bp0, g0 = c_grad(x)
            mx.eval(l0, bp0, g0)
            l1, bp1, g1 = c_grad(x)
            mx.eval(l1, bp1, g1)
            gn, lr_val = c_apply(g0, g1)
            mx.eval(m.state, opt.state, gn, lr_val)
            lrs.append(float(lr_val.item()))
            bpbs.append(float(bp0.item()))
        print(f"  [{name:16s}] LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]}")
        assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.4
