"""Pre-flight verification tests for Milestone 51 (Public Benchmark Scorer + 50M SFT v4 Q&A)."""
from pathlib import Path
import random
import tempfile

import mlx.core as mx
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.fair_hybrid import FairHybridConfig
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.posttrain_v4_qa import (
    _EVAL_DOC_KEYS,
    _TRAIN_DOC_KEYS,
    STOP_MARKER,
    build_sft_v4_qa_windows,
    eval_doc_qa_long_context,
    gen_train_doc_qa_example,
)
from brec.public_eval import score_continuations_batched


def _build_toy_model_and_tok():
    corpus = (
        "### User\nDocument:\n[CONFIG] batch_stride = 4821\nQuestion: What is the numeric value of batch_stride?\n\n"
        "### Assistant\nThe numeric value of batch_stride is 4821.\n### End\n"
        "Question: What is the capital of France?\nAnswer: Paris\n"
        "def is_palindrome(s): return s == s[::-1]\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        tok = build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=128,
    )
    m = BReCDM6LModel(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    mx.eval(m.parameters())
    return m, tok


def test_1_batched_right_padded_loglikelihood_matches_single_seq_exact():
    mx.random.seed(511)
    model, tok = _build_toy_model_and_tok()
    pairs = [
        ("Question: What is 2 + 2?\nAnswer:", " 4"),
        ("Question: Write a short Python function to reverse a string.\nAnswer:", " def rev(s): return s[::-1]"),
        ("Question: Capital of France?\nAnswer:", " Paris"),
        ("Question: What is BReC?\nAnswer:", " A Dual-Memory model."),
    ]
    batched = score_continuations_batched(model, tok, pairs, batch_size=4)
    singles = [score_continuations_batched(model, tok, [p], batch_size=1)[0] for p in pairs]
    max_diff = max(abs(a[0] - b[0]) for a, b in zip(batched, singles))
    print(f"\n  [test_1] Batched vs B=1 log-likelihood max_diff={max_diff:.2e}")
    assert max_diff < 1e-4, f"Right-padding leaked into causal log-likelihood: {max_diff}"


def test_2_sft_v4_doc_qa_strictly_disjoint_and_bounded_length():
    assert set(_TRAIN_DOC_KEYS).isdisjoint(set(_EVAL_DOC_KEYS))
    rng = random.Random(512)
    for _ in range(30):
        ex = gen_train_doc_qa_example(rng, max_bytes=1650)
        assert "### User\n" in ex and "### Assistant\n" in ex and STOP_MARKER in ex
        assert len(ex.encode("utf-8")) <= 2000
        for forbidden in ("secret_alpha", "secret_beta", "target_pin", "decoy_head", "telemetry_beacon_id", "archive_vault_pin"):
            assert forbidden not in ex
    print("\n  [test_2] SFT v4 Document Q&A strictly disjoint & <= 2 KB verified")


def test_3_sft_v4_window_builder_and_doc_qa_evaluator():
    mx.random.seed(513)
    model, tok = _build_toy_model_and_tok()
    replay = np.random.default_rng(9).integers(0, tok.get_vocab_size(), size=32 * 128, dtype=np.uint16)
    sft_w, rep_w, stats = build_sft_v4_qa_windows(tok, replay, seq_len=128, n_sft_windows=12, use_hf_pools=False)
    assert sft_w.shape == (12, 128) and rep_w.shape == (12, 128)
    eng = StaticBReCDM6LEngine(model, global_cap=1536)
    ev = eval_doc_qa_long_context(eng, tok, contexts_bytes=(1024,), n_trials=2)
    assert "1K" in ev and ev["1K"]["n_trials"] == 2
    print(f"\n  [test_3] SFT v4 builder & Doc Q&A evaluator PASSED (stats={stats})")


def test_4_saved_50m_and_18m_flagship_checkpoints_exist():
    assert Path("runs/m25_overnight/27_brec_dm6l_50m_1500m/model.safetensors").exists()
    assert Path("runs/m25_overnight/22_brec_dm6l_18m_500m/model.safetensors").exists()
