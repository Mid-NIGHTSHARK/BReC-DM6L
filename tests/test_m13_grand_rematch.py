from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.kv_infer import generate_greedy_kv_cached, step_dense_b0_kv, step_morphchar_kv
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.pareto_m12 import (
    DenseB0MuonRef,
    DenseB0RefConfig,
    MorphCharTinyConfig,
    MorphCharV4TinyModel,
)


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


def test_1_incremental_kv_cache_exact_logit_parity_both_models():
    print("\n=== M13 TEST 1: Incremental KV-Cache vs Full-Parallel Exact Logit Parity (< 1e-5) ===")
    mx.random.seed(7)
    cfg_mc = MorphCharTinyConfig(vocab_size=256, n_layers=8)
    m_mc = MorphCharV4TinyModel(cfg_mc, np.random.randint(32, 122, size=(256, 12), dtype=np.int32))
    cfg_b0 = DenseB0RefConfig(vocab_size=256, n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=512)
    m_b0 = DenseB0MuonRef(cfg_b0)
    mx.eval(m_mc.parameters(), m_b0.parameters())

    x = mx.random.randint(0, 256, (1, 20), dtype=mx.int32)
    for name, m, step_fn in [
        ("MorphChar-v4-7M (4-bank 2:1KV)", m_mc, step_morphchar_kv),
        ("DenseB0MuonRef  (4-bank full )", m_b0, step_dense_b0_kv),
    ]:
        e_eff = m.compute_effective_embeddings()
        full_logits = m(x, e_eff=e_eff)

        # Prefill 12 tokens, then decode 8 tokens one-by-one incrementally
        h_pre, cache = step_fn(m, e_eff, x[:, :12], kv_cache=None, offset=0)
        step_logits = [h_pre @ e_eff.T]
        for t in range(12, 20):
            h_t, cache = step_fn(m, e_eff, x[:, t : t + 1], kv_cache=cache, offset=t)
            step_logits.append(h_t @ e_eff.T)
        inc_logits = mx.concatenate(step_logits, axis=1)
        mx.eval(full_logits, inc_logits)
        max_err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  {name} | max_logit_diff = {max_err:.2e} | kv_banks={len(cache)}")
        assert max_err < 1e-5


def test_2_kv_cached_generation_is_bit_identical_to_full_context():
    print("\n=== M13 TEST 2: Incremental KV-Cached Greedy Decode == Full-Context Greedy Decode ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    m_mc = MorphCharV4TinyModel(MorphCharTinyConfig(vocab_size=tok.get_vocab_size(), n_layers=4), vb)
    m_b0 = DenseB0MuonRef(DenseB0RefConfig(vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=512))
    mx.eval(m_mc.parameters(), m_b0.parameters())

    prompt = "def fibonacci(n):\n    if"
    for name, m in [("MorphChar-v4-7M", m_mc), ("DenseB0MuonRef", m_b0)]:
        txt_ref, _ = m.generate(prompt, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
        txt_kv, st_kv = generate_greedy_kv_cached(m, tok, prompt, max_new_bytes=48)
        print(f"  {name:16s} | bit_identical={txt_ref == txt_kv} | kv_kb={st_kv['kv_fp16_kb']} | bps={st_kv['decode_bytes_per_sec']}")
        assert txt_ref == txt_kv


def test_3_checkpoint_save_and_reload_exactness():
    print("\n=== M13 TEST 3: MorphChar-v4-7M Weight Save & Reload Exactness ===")
    mx.random.seed(11)
    cfg = MorphCharTinyConfig(vocab_size=256, n_layers=4)
    vb = np.random.randint(32, 122, size=(256, 12), dtype=np.int32)
    m1 = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m1.parameters())
    x = mx.random.randint(0, 256, (1, 16), dtype=mx.int32)
    y1 = m1(x)
    mx.eval(y1)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.safetensors"
        m1.save_weights(str(p))
        m2 = MorphCharV4TinyModel(cfg, vb)
        m2.load_weights(str(p))
        mx.eval(m2.parameters())
        y2 = m2(x)
        mx.eval(y2)
        diff = float(mx.max(mx.abs(y1 - y2)).item())
        print(f"  save_reload_max_diff = {diff:.2e}")
        assert diff == 0.0
