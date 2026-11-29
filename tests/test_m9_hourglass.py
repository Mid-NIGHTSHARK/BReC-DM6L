from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.hourglass import HourglassConfig, HourglassMorphCharModel
from brec.morphchar import (
    MORPHCHAR_V2_PATTERN,
    build_morphchar_tokenizer,
    extract_vocab_byte_tables,
)
from scripts.run_m9_hourglass import build_hourglass_trainer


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


def test_1_hourglass_13m_param_budget_and_even_odd_causality():
    print("\n=== M9 TEST 1: Hourglass-13M Param Budget & Strict Causality on EVEN (L=32) & ODD (L=31) ===")
    mx.random.seed(7)
    cfg = HourglassConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = HourglassMorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | char_head8k={pc['char_head']/1e6:.2f}M | outer2L={pc['outer']/1e6:.2f}M "
        f"| bridge={pc['bridge']/1e6:.2f}M | core6L={pc['core']/1e6:.2f}M | mtp1={pc['mtp']/1e6:.2f}M"
    )
    assert 12.8 <= p_tot <= 14.0

    # Check BOTH even (L=32) and odd (L=31) causality, AND exact prefix parity between L=31 and L=32!
    x_even = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x_mut_even = mx.concatenate([x_even[:, :15], mx.random.randint(0, cfg.vocab_size, (2, 17), dtype=mx.int32)], axis=1)
    y_even = m(x_even)
    y_mut_even = m(x_mut_even)
    y_odd = m(x_even[:, :31])
    y_len1 = m(x_even[:, :1])
    mx.eval(y_even, y_mut_even, y_odd, y_len1)

    leak_cut15 = float(mx.max(mx.abs(y_even[:, :15, :] - y_mut_even[:, :15, :])).item())
    odd_even_diff = float(mx.max(mx.abs(y_even[:, :31, :] - y_odd)).item())
    len1_diff = float(mx.max(mx.abs(y_even[:, :1, :] - y_len1)).item())
    print(f"  leak_cut15={leak_cut15:.2e} | odd31_vs_even32_diff={odd_even_diff:.2e} | len1_diff={len1_diff:.2e}")
    assert leak_cut15 < 1e-5
    assert odd_even_diff < 1e-5
    assert len1_diff < 1e-5


def test_2_folded_embedding_and_single_pass_speculative_parity():
    print("\n=== M9 TEST 2: Folded E_eff Exactness & 1-Pass Lossless Speculative Decoding Parity ===")
    mx.random.seed(9)
    tok = _build_toy_tokenizer()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = HourglassConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        n_core_layers=4, outer_ffn=384, core_ffn=512, id_rank=64, mtp_heads=1,
    )
    m = HourglassMorphCharModel(cfg, vb)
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


def test_3_zero_core_ablation_hook():
    print("\n=== M9 TEST 3: Zero-Core Ablation Hook Verification ===")
    mx.random.seed(11)
    tok = _build_toy_tokenizer()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = HourglassConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        n_core_layers=4, outer_ffn=384, core_ffn=512, id_rank=64, mtp_heads=1,
    )
    m = HourglassMorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 4).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    _, b_full, _ = m.compute_loss(x, mx.array(lens, dtype=mx.int32), include_mtp=False, zero_core=False)
    _, b_zc, _ = m.compute_loss(x, mx.array(lens, dtype=mx.int32), include_mtp=False, zero_core=True)
    mx.eval(b_full, b_zc)
    print(f"  bpb_full={float(b_full.item()):.4f} | bpb_zero_core={float(b_zc.item()):.4f}")
    assert abs(float(b_full.item()) - float(b_zc.item())) > 1e-4


def test_4_compiled_lr_schedule_trains_hourglass_cleanly():
    print("\n=== M9 TEST 4: Compiled Trainer Climbs LR, Uniform Step-0 BPB, & Trains Core + CharHead ===")
    mx.random.seed(13)
    tok = _build_toy_tokenizer()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = HourglassConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        n_core_layers=4, outer_ffn=384, core_ffn=512, id_rank=64, mtp_heads=1,
    )
    m = HourglassMorphCharModel(cfg, vb)
    mx.eval(m.parameters())
    w_core_before = np.asarray(m.pair_unmerge.weight).copy()

    opt, c_grad, c_apply = build_hourglass_trainer(m, mx.array(lens, dtype=mx.int32), peak_lr=2e-3, total_steps=10, warmup_steps=3)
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

    w_core_delta = float(np.max(np.abs(np.asarray(m.pair_unmerge.weight) - w_core_before)))
    print(f"  LRs={[round(v, 5) for v in lrs]} | gnorms={[round(v, 2) for v in gnorms]} | BPBs={[round(v, 3) for v in bpbs]} | unmerge_delta={w_core_delta:.4f}")
    assert bpbs[0] < 5.5
    assert gnorms[0] < 15.0
    assert max(lrs) >= 1.8e-3
    assert bpbs[-1] < bpbs[0] - 0.5
    assert w_core_delta > 1e-4
