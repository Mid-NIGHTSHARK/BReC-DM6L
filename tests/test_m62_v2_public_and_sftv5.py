"""Pre-flight verification tests for Milestone 62 (v2 Public Benchmarks & SFT v5 32 KB Instruct)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.brec_dm6l_m60 import StaticBReCDM6LM60Engine
from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel
from brec.fair_hybrid import FairHybridConfig
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.posttrain_v3 import eval_distractor_needle_v3
from brec.posttrain_v4_qa import eval_doc_qa_long_context
from brec.public_eval import score_continuations_batched
from scripts.run_m62_50m_v2_public_and_sftv5 import build_sft_v5_qa_windows


def _build_toy_v2_and_tok():
    corpus = (
        "### User\nDocument:\n[CONFIG] batch_stride = 4819\nQuestion: What is batch_stride?\n"
        "### Assistant\nThe numeric value of batch_stride is 4819.\n### End\n"
        "def add(a, b): return a + b\n"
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
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=128, use_checkpoint=False,
    )
    m = BReCDM6LV250MModel(
        cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, engram_d_emb_head=16,
        engram_bigram_sizes=(521, 509, 503, 499), engram_trigram_sizes=(1031, 1021, 1019, 1013),
    )
    mx.eval(m.parameters())
    return m, tok


def test_1_m62_public_eval_loglikelihood_parity_on_v2():
    mx.random.seed(621)
    m, tok = _build_toy_v2_and_tok()
    pairs = [
        ("def add(a, b):", " return a + b"),
        ("Question: What is", " 4819"),
        ("### User\nHello", "\n### Assistant\nHi"),
    ]
    batched = score_continuations_batched(m, tok, pairs, batch_size=3)
    single = [score_continuations_batched(m, tok, [p], batch_size=1)[0] for p in pairs]
    for (b_ll, b_norm, b_ok), (s_ll, s_norm, s_ok) in zip(batched, single):
        assert b_ok == s_ok
        assert abs(b_ll - s_ll) < 1e-4, f"Batched vs single LL mismatch: {b_ll} vs {s_ll}"
        assert abs(b_norm - s_norm) < 1e-4, f"Batched vs single norm LL mismatch: {b_norm} vs {s_norm}"


def test_2_m62_sft_v5_windows_and_static_engine_doc_qa():
    mx.random.seed(622)
    m, tok = _build_toy_v2_and_tok()
    replay = np.random.default_rng(7).integers(0, tok.get_vocab_size(), size=24 * 128, dtype=np.uint16)
    sft_w, rep_w, stats = build_sft_v5_qa_windows(tok, replay, seq_len=128, n_sft_windows=12, use_hf_pools=False)
    assert sft_w.shape == (12, 128) and rep_w.shape == (12, 128)
    assert stats["sft_windows"] == 12
    eng = StaticBReCDM6LM60Engine(m, global_cap=1024)
    ev_qa = eval_doc_qa_long_context(eng, tok, contexts_bytes=(1024,), n_trials=2)
    ev_dn = eval_distractor_needle_v3(eng, tok, contexts_bytes=(1024,), n_trials=2, seed=11)
    assert "1K" in ev_qa and "1K" in ev_dn


def test_3_m62_flagship_v2_checkpoints_exist():
    for p in (
        "runs/m25_overnight/40_brec_dm6l_v2_18m_500m/model.safetensors",
        "runs/m25_overnight/43_brec_dm6l_v2_50m_1500m/model.safetensors",
        "runs/m25_overnight/m51_summary.json",
    ):
        assert Path(p).exists(), f"Missing required artifact: {p}"
