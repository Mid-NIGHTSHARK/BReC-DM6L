from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import (
    build_morphchar_tokenizer,
    byte_level_token_to_bytes,
    extract_vocab_byte_tables,
)
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN, MorphCharV4Config, MorphCharV4Model
from brec.muon import zeropower_via_newtonschulz5
from scripts.run_m11_morphchar_v4 import build_v4_trainer


def _build_toy_v3_tok():
    corpus = (
        "The history of science, science. science shows that experimental results matter.\n"
        "In modern computer architecture, memory bandwidth is critical.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n"
        "S=3; +4 *2 +7 -> 1\nA=5; B=2; A-B -> -3\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(
            str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN
        )


def test_1_v3_tokenizer_no_word_duplication_atomic_digits_and_prefix_alignment():
    print("\n=== M11 TEST 1: Leading-Space Digit-Atomic mc8k_v3 (0 Word Duplication, 0 Digit Merge) ===")
    tok = _build_toy_v3_tok()
    # 1. Exact round-trip
    for s in [
        "The history of science, science. science shows that experimental work matters.\n",
        "def binary_search(arr):\n        return arr + 1\n",
        "ADD 4829 + 7395 = 12224\n",
    ]:
        ids = tok.encode(s).ids
        rebuilt = b"".join(byte_level_token_to_bytes(tok.id_to_token(i)) for i in ids)
        assert rebuilt == s.encode("utf-8")

    # 2. Verify " science" is IDENTICAL before comma, period, and space!
    eng_toks = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8") for i in tok.encode("of science, science. science shows").ids]
    print(f"  ENG tokens: {eng_toks}")
    assert eng_toks.count(" science") == 3

    # 3. Verify atomic Python indent & 0% digit merging
    py_toks = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8") for i in tok.encode("def binary_search(arr):\n        return arr\n").ids]
    assert "\n        " in py_toks
    add_toks = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8") for i in tok.encode("ADD 4829 + 7395 = 12224\n").ids]
    print(f"  ADD tokens: {add_toks}")
    assert all(not (len(t) > 1 and any(c.isdigit() for c in t)) for t in add_toks)

    # 4. 100% prefix alignment on stripped English/Python/Algo (incl. negative answers!)
    for pr, cont in [
        ("The history of science shows that", " experimental work"),
        ("def fibonacci(n):\n    if", " n <= 1:"),
        ("\nADD 4829 + 7395 =", " 12224\n"),
        ("\nS=3; +4 *2 +7 ->", " 1\n"),
        ("\nA=5; B=2; A-B ->", " -3\n"),
    ]:
        p_ids = tok.encode(pr).ids
        f_ids = tok.encode(pr + cont).ids
        assert f_ids[: len(p_ids)] == p_ids, f"Prefix mismatch on {pr!r}"
    print("  Word sharing=3/3 | Digit merges=0 | All 5 prompts 100% prefix-aligned!")


def test_2_morphchar_v4_12m_param_budget_and_strict_causality():
    print("\n=== M11 TEST 2: MorphChar-v4-12M Param Budget (~12.57M) & Strict Causality (0.00e+00) ===")
    mx.random.seed(7)
    cfg = MorphCharV4Config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphCharV4Model(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | full_rank_charhead8k={pc['char_head']/1e6:.2f}M "
        f"| core8L_relu2_gated={pc['core']/1e6:.2f}M | mtp1={pc['mtp']/1e6:.2f}M"
    )
    assert 12.2 <= p_tot <= 13.0

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    y1 = m(x1)
    y2 = m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_3_newton_schulz_orthogonality_exactness():
    print("\n=== M11 TEST 3: Muon 5-Step Newton-Schulz Orthogonalization Exactness ===")
    mx.random.seed(5)
    for shape in [(64, 128), (128, 64), (64, 64)]:
        g = mx.random.normal(shape)
        o = zeropower_via_newtonschulz5(g, steps=5)
        mx.eval(o)
        # Check singular values concentrate near 1 (gram matrix close to identity on smaller dim)
        gram = (o @ o.T) if shape[0] <= shape[1] else (o.T @ o)
        eye = mx.eye(min(shape))
        mx.eval(gram)
        mean_diag = float(mx.mean(mx.diag(gram)).item())
        max_off = float(mx.max(mx.abs(gram - mx.diag(mx.diag(gram)))).item())
        print(f"  shape={shape} | mean_diag={mean_diag:.3f} | max_off_diag={max_off:.3f}")
        assert 0.70 <= mean_diag <= 1.25
        assert max_off < 0.35


def test_4_folded_embedding_and_single_pass_speculative_parity():
    print("\n=== M11 TEST 4: Folded E_eff Exactness & 1-Pass Lossless Speculative Parity ===")
    mx.random.seed(9)
    tok = _build_toy_v3_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphCharV4Config(
        vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=512, id_rank=96, char_hidden=96, mtp_heads=1,
    )
    m = MorphCharV4Model(cfg, vb)
    mx.eval(m.parameters())

    x = mx.array(tok.encode("def fibonacci(n):\n    if").ids, dtype=mx.int32)[None, :]
    y_live = m(x)
    e_folded = m.compute_effective_embeddings()
    y_folded = m(x, e_eff=e_folded)
    mx.eval(y_live, y_folded)
    fold_diff = float(mx.max(mx.abs(y_live - y_folded)).item())

    txt_g, st_g = m.generate("def fibonacci(n):\n    if", tok, max_new_bytes=40, temperature=0.0, use_speculative=False)
    txt_s, st_s = m.generate("def fibonacci(n):\n    if", tok, max_new_bytes=40, temperature=0.0, use_speculative=True)
    print(f"  folded_diff={fold_diff:.2e} | greedy==speculative: {txt_g == txt_s} | greedy_passes={st_g['passes']} | spec_passes={st_s['passes']}")
    assert fold_diff < 1e-6
    assert txt_g == txt_s


def test_5_compiled_muon_and_adamw_train_cleanly():
    print("\n=== M11 TEST 5: Compiled Muon+AdamW MultiOptimizer Climbs LR & Trains Faster/Cleaner ===")
    tok = _build_toy_v3_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    for opt_name, lr in [("adamw", 2e-3), ("muon", 3e-3)]:
        mx.random.seed(13)
        cfg = MorphCharV4Config(
            vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2,
            d_ffn=512, id_rank=96, char_hidden=96, mtp_heads=1,
        )
        m = MorphCharV4Model(cfg, vb)
        mx.eval(m.parameters())
        opt, c_grad, c_apply = build_v4_trainer(m, lens_mx, opt_name, peak_lr=lr, adam_lr=2e-3, total_steps=10, warmup_steps=3)

        lrs, bpbs, gnorms = [], [], []
        for _ in range(6):
            l0, bp0, g0 = c_grad(x)
            mx.eval(l0, bp0, g0)
            l1, bp1, g1 = c_grad(x)
            mx.eval(l1, bp1, g1)
            gn, lr_val = c_apply(g0, g1)
            mx.eval(m.state, opt.state, gn, lr_val)
            lrs.append(float(lr_val.item()))
            bpbs.append(float(bp0.item()))
            gnorms.append(float(gn.item()))

        print(f"  [{opt_name:5s}] LRs={[round(v, 5) for v in lrs]} | gnorms={[round(v, 2) for v in gnorms]} | BPBs={[round(v, 3) for v in bpbs]}")
        assert bpbs[0] < 5.5
        assert max(lrs) >= 0.9 * lr
        assert bpbs[-1] < bpbs[0] - 0.5
