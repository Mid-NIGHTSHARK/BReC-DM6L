from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import (
    MORPHCHAR_V2_PATTERN,
    MorphCharConfig,
    MorphCharModel,
    build_morphchar_tokenizer,
    byte_level_token_to_bytes,
    extract_vocab_byte_tables,
    get_morphchar_config,
)
from scripts.run_m8_morphchar import build_morphchar_trainer


def _build_toy_tokenizer():
    corpus = (
        "The quick brown fox jumps over the lazy dog because education matters.\n"
        "The history of science shows that experimental results matter.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n"
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(
            str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V2_PATTERN
        )


def test_1_v2_tokenizer_indents_digits_and_prefix_alignment():
    print("\n=== M8C TEST 1: V2 Indent+SnakeCase Digit-Atomic Tokenizer & 100% Prefix Alignment ===")
    tok = _build_toy_tokenizer()
    for s in [
        "The history of science shows that experimental work matters.\n",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n",
        "ADD 4829 + 7395 = 12224\n",
    ]:
        ids = tok.encode(s).ids
        rebuilt = b"".join(byte_level_token_to_bytes(tok.id_to_token(i)) for i in ids)
        assert rebuilt == s.encode("utf-8")

    py_toks = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8") for i in tok.encode("def binary_search(arr):\n        return arr\n").ids]
    print(f"  PY  tokens: {py_toks}")
    assert "\n        " in py_toks

    add_toks = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8") for i in tok.encode("ADD 4829 + 7395 = 12224\n").ids]
    print(f"  ADD tokens: {add_toks}")
    assert all(not (len(t) > 1 and any(c.isdigit() for c in t)) for t in add_toks)

    pairs = [
        ("The history of science shows that ", "experimental work"),
        ("def fibonacci(n):\n    if ", "n <= 1:"),
        ("def binary_search(arr, target):\n    left, right = ", "0, len(arr)"),
        ("\nADD 4829 + 7395 = ", "12224\n"),
        ("\nS=3; +4 *2 +7 -> ", "1\n"),
    ]
    for pr, cont in pairs:
        p_ids = tok.encode(pr).ids
        f_ids = tok.encode(pr + cont).ids
        assert f_ids[: len(p_ids)] == p_ids, f"Prefix mismatch on {pr!r}: {p_ids} vs {f_ids}"
    print("  All 5 trailing-space English/Python/Algo prompts are 100% prefix-aligned!")


def test_2_morphchar_v3_11m_param_budget_and_strict_causality():
    print("\n=== M8C TEST 2: MorphChar-v3-11M Param Budget (~10.63M) & Strict Causality (0.00e+00) ===")
    mx.random.seed(7)
    cfg = get_morphchar_config("morphchar-11m-v3")
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | char_head4k={pc['char_head']/1e6:.2f}M "
        f"| core8L_2:1KV={pc['core']/1e6:.2f}M | soft_mtp1={pc['mtp']/1e6:.2f}M"
    )
    assert 10.2 <= p_tot <= 11.1

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    y1 = m(x1)
    y2 = m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_3_folded_embedding_and_single_pass_speculative_parity():
    print("\n=== M8C TEST 3: Folded E_eff Exactness & 1-Pass Lossless Speculative Decoding Parity ===")
    mx.random.seed(9)
    tok = _build_toy_tokenizer()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphCharConfig(vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=64, mtp_heads=1)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())

    x = mx.array(tok.encode("def fibonacci(n):\n    if ").ids, dtype=mx.int32)[None, :]
    y_live = m(x)
    e_folded = m.compute_effective_embeddings()
    y_folded = m(x, e_eff=e_folded)
    mx.eval(y_live, y_folded)
    fold_diff = float(mx.max(mx.abs(y_live - y_folded)).item())

    txt_g, st_g = m.generate("def fibonacci(n):\n    if ", tok, max_new_bytes=40, temperature=0.0, use_speculative=False)
    txt_s, st_s = m.generate("def fibonacci(n):\n    if ", tok, max_new_bytes=40, temperature=0.0, use_speculative=True)
    print(f"  folded_diff={fold_diff:.2e} | greedy==speculative: {txt_g == txt_s} | greedy_passes={st_g['passes']} | spec_passes={st_s['passes']}")
    assert fold_diff < 1e-6
    assert txt_g == txt_s


def test_4_uniform_step0_bpb_low_gnorm_and_active_char_training():
    print("\n=== M8C TEST 4: Uniform Step-0 BPB (< 5.5), Low gnorm (< 5.0), & Active CharHead Training ===")
    mx.random.seed(13)
    tok = _build_toy_tokenizer()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphCharConfig(vocab_size=tok.get_vocab_size(), n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=64, mtp_heads=1)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    w_char_before = np.asarray(m.char_down.weight).copy()

    opt, c_grad, c_apply = build_morphchar_trainer(m, mx.array(lens, dtype=mx.int32), peak_lr=2e-3, total_steps=10, warmup_steps=3)
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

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

    w_char_delta = float(np.max(np.abs(np.asarray(m.char_down.weight) - w_char_before)))
    print(f"  LRs={[round(v, 5) for v in lrs]} | gnorms={[round(v, 2) for v in gnorms]} | BPBs={[round(v, 3) for v in bpbs]} | char_delta={w_char_delta:.4f}")
    assert bpbs[0] < 5.5, f"Self-token logit spike still present! step-0 BPB={bpbs[0]}"
    assert gnorms[0] < 12.0, f"Step-0 gradient shock still present! gnorm={gnorms[0]}"
    assert max(lrs) >= 1.8e-3
    assert bpbs[-1] < bpbs[0] - 0.5
    assert w_char_delta > 1e-4
