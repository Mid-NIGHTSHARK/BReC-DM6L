from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import (
    MorphCharConfig,
    MorphCharModel,
    byte_level_token_to_bytes,
    extract_vocab_byte_tables,
)
from brec.supermorph import build_supermorph_tokenizer, get_supermorph_config
from scripts.run_m8_morphchar import build_morphchar_trainer


def _build_toy_supermorph():
    corpus = (
        "The history of the science of the world shows that in the end of the day education matters.\n"
        "In modern computer architecture, memory bandwidth of the system is critical in the field.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    if left <= right:\n        return left\n"
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"
    ) * 50
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "sm_tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_supermorph_tokenizer(
            str(src),
            out,
            stage1_vocab=384,
            total_vocab=480,
            stage1_sample_mb=1.0,
            stage2_sample_mb=1.0,
            max_super_bytes=16,
            batch_k=16,
            min_pair_count=4,
        )


def test_1_supermorph_tokenizer_superwords_digits_and_algo_alignment():
    print("\n=== M10 TEST 1: 2-Stage Superword Formation, 0% Digit Merging, & 100% Algo Prefix Alignment ===")
    tok, info = _build_toy_supermorph()
    print(f"  stage2_added={info['stage2_superwords_added']} | reduction=-{info['s2_sample_token_reduction_pct']}% | sample={info['top_superwords'][:8]}")
    assert info["stage2_superwords_added"] >= 15

    # 1. Exact lossless round-trip
    for s in [
        "The history of the science shows that in the end education matters.\n",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n",
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n",
    ]:
        ids = tok.encode(s).ids
        rebuilt = b"".join(byte_level_token_to_bytes(tok.id_to_token(i)) for i in ids)
        assert rebuilt == s.encode("utf-8")

    # 2. Verify actual multi-word / indent superwords exist in vocab
    vocab_bytes = [byte_level_token_to_bytes(tok.id_to_token(i)).decode("utf-8", errors="replace") for i in range(tok.get_vocab_size())]
    has_super = any(("of the" in t) or ("\n        return" in t) or ("\n    if" in t) for t in vocab_bytes)
    assert has_super, f"No expected multi-word/indent superwords formed! Sample: {info['top_superwords']}"

    # 3. ZERO digit merging across the entire vocabulary!
    digit_violations = [t for t in vocab_bytes if len(t) > 1 and any(c.isdigit() for c in t)]
    assert not digit_violations, f"Digit merged into superword! {digit_violations[:5]}"

    # 4. 100% exact prefix alignment on ALL Algo prompts
    for pr, cont in [
        ("\nADD 4829 + 7395 = ", "12224\n"),
        ("\nS=3; +4 *2 +7 -> ", "1\n"),
    ]:
        p_ids = tok.encode(pr).ids
        f_ids = tok.encode(pr + cont).ids
        assert f_ids[: len(p_ids)] == p_ids, f"Algo prefix mismatch: {p_ids} vs {f_ids}"
    print("  Lossless round-trip=OK | Digit violations=0 | Algo prefix alignment=100%!")


def test_2_supermorph_12m_param_budget_and_strict_causality():
    print("\n=== M10 TEST 2: SuperMorphChar-12M Param Budget (~12.05M) & Strict Causality (0.00e+00) ===")
    mx.random.seed(7)
    cfg = get_supermorph_config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | char_head8k={pc['char_head']/1e6:.2f}M "
        f"| core8L_ffn896_2:1KV={pc['core']/1e6:.2f}M | soft_mtp1={pc['mtp']/1e6:.2f}M"
    )
    assert 11.6 <= p_tot <= 12.5

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    y1 = m(x1)
    y2 = m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_3_folded_embedding_and_single_pass_speculative_parity():
    print("\n=== M10 TEST 3: Folded E_eff Exactness & 1-Pass Lossless Speculative Parity (16B CharHead) ===")
    mx.random.seed(9)
    tok, _ = _build_toy_supermorph()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphCharConfig(
        vocab_size=tok.get_vocab_size(), max_token_bytes=16, d_char=16, char_hidden=64,
        n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=64, mtp_heads=1,
    )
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


def test_4_compiled_lr_schedule_trains_supermorph_cleanly():
    print("\n=== M10 TEST 4: Compiled Trainer Climbs LR, Uniform Step-0 BPB, & Trains 16B CharHead ===")
    mx.random.seed(13)
    tok, _ = _build_toy_supermorph()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphCharConfig(
        vocab_size=tok.get_vocab_size(), max_token_bytes=16, d_char=16, char_hidden=64,
        n_layers=4, d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=64, mtp_heads=1,
    )
    m = MorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    w_char_before = np.asarray(m.char_down.weight).copy()

    opt, c_grad, c_apply = build_morphchar_trainer(m, mx.array(lens, dtype=mx.int32), peak_lr=2e-3, total_steps=10, warmup_steps=3)
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 8).ids[:48]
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
    assert bpbs[0] < 5.5
    assert gnorms[0] < 15.0
    assert max(lrs) >= 1.8e-3
    assert bpbs[-1] < bpbs[0] - 0.5
    assert w_char_delta > 1e-4
