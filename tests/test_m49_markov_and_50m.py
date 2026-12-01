"""Pre-flight verification tests for Milestone 49 (Markov Tape-Popping CoT + 50M Candidate Geometry)."""
from pathlib import Path
import random
import tempfile

import mlx.core as mx
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.fair_hybrid import FairHybridConfig
from brec.markov_cot import (
    build_markov_cot_windows,
    eval_markov_ood_suite,
    gen_pop_add,
    gen_pop_mod,
    gen_pop_trace,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def _build_toy_tok():
    corpus = (
        "POP_ADD 9284+5937 => 9+5+0=14 | 284+937 c1 o4; + c1 o4222; c1 | DONE 42221\n"
        "POP_MOD 3 | +4 *2 +7 => 3+4=7 | *2 +7; 7*2=4 | +7; 4+7=1 | DONE 1\n"
        "POP_TRACE a=2 b=5 c=1 | a=b+1 ?b => a=6 b=5 c=1 | ?b DONE 5\n"
        "def compute_stats(values):\n    return sum(values)\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_markov_generators_exactness_1_to_12_digits_and_hops():
    rng = random.Random(491)
    for d in (1, 2, 3, 4, 7, 12):
        for _ in range(25):
            p, c, ans = gen_pop_add(rng, d, rng.choice([d, max(1, d - 1)]))
            assert "=>" in p and "DONE " in c
            rans = c.split("DONE ")[-1].strip()
            assert rans[::-1] == ans, f"POP_ADD mismatch: {p} {c} vs {ans}"
    for h in (1, 2, 4, 8, 12):
        for _ in range(25):
            p, c, ans = gen_pop_mod(rng, h)
            assert c.strip().endswith(f"| DONE {ans}")
            p, c, ans = gen_pop_trace(rng, h)
            assert c.strip().endswith(f"DONE {ans}")
    print("\n  [test_1] Markov POP_ADD / POP_MOD / POP_TRACE verified exact across lengths 1..12")


def test_2_markov_window_builder_and_ood_evaluator():
    mx.random.seed(492)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    replay = np.random.default_rng(7).integers(0, v_sz, size=32 * 128, dtype=np.uint16)
    sft_w, rep_w = build_markov_cot_windows(tok, replay, seq_len=128, n_sft_windows=12, seed=7)
    assert sft_w.shape == (12, 128) and rep_w.shape == (12, 128)

    m = BReCDM6LModel(
        FairHybridConfig(vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
                         d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=128),
        vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32,
    )
    mx.eval(m.parameters())
    eng = StaticBReCDM6LEngine(m, global_cap=768)
    ev = eval_markov_ood_suite(eng, tok, n_per_task=2)
    assert "id_3_4" in ev and "ood_6_9" in ev and "extreme_10_12" in ev
    print("\n  [test_2] Markov builder & 3-tier OOD evaluator PASSED")


def test_3_50m_candidate_configs_valid_0dim_and_budgets():
    vb = np.zeros((16384, 16), dtype=np.int32)
    cfg_a = FairHybridConfig(
        name="dm6l-50m-d768-wide", vocab_size=16384, max_token_bytes=16,
        d_char=24, char_hidden=384, id_rank=384, d_model=768, n_heads=12, n_kv_heads=4, d_ffn=3584, seq_len=736,
    )
    m_a = BReCDM6LModel(cfg_a, vb, fg2_heads=8, fg2_d_head=32, fg2_chunk_size=32)
    assert_no_zero_dim_params(m_a)
    pa = m_a.count_parameters()["total"]
    print(f"\n  [test_3] DM6L-50M-d768-wide budget={pa/1e6:.2f}M")
    assert 47e6 <= pa <= 54e6


def test_4_saved_m48_checkpoint_exists():
    p = Path("runs/m25_overnight/24_brec_dm6l_18m_sftv3/model.safetensors")
    assert p.exists(), f"Missing M48 checkpoint: {p}"
