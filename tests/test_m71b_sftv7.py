"""Preflight unit tests for Milestone 71B (assistant-only masking, disjointness, ssmax grad flow)."""
import random
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from brec.eval_untargeted import _RULER_CODENAMES, _RULER_FILLER, wilson_ci95
from brec.posttrain_v4_qa import _EVAL_DOC_FILLER, _EVAL_DOC_KEYS, _TRAIN_DOC_FILLER, _TRAIN_DOC_KEYS
from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel
from brec.fair_hybrid import FairHybridConfig
from scripts.run_m71b_91m_sftv7 import (
    _zero_ssmax_grads,
    compute_masked_sft_loss,
    encode_masked_pair,
    gen_train_doc_qa_pair,
    split_kv_retrieval_pair,
)


def test_disjoint_ruler_and_docqa_schemas():
    assert set(_RULER_CODENAMES).isdisjoint(_TRAIN_DOC_KEYS)
    assert set(_RULER_CODENAMES).isdisjoint(_EVAL_DOC_KEYS)
    assert set(_RULER_FILLER).isdisjoint(_TRAIN_DOC_FILLER)
    assert set(_RULER_FILLER).isdisjoint(_EVAL_DOC_FILLER)
    em, lo, hi = wilson_ci95(32, 64)
    assert em == 50.0 and 37.0 < lo < 39.0 and 61.0 < hi < 63.0


def test_assistant_only_mask_exact_and_zero_prompt_loss():
    tok = Tokenizer.from_file("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    rng = random.Random(71)
    p, r = gen_train_doc_qa_pair(rng, min_bytes=500, max_bytes=900, n_decoys=2)
    ids, msk = encode_masked_pair(tok, p, r)
    assert len(ids) == len(msk)
    assert sum(msk) > 5 and sum(msk) < len(ids) * 0.25
    # Decoded unmasked tail must contain the assistant answer and zero [CONFIG] filler
    ans_toks = [tid for tid, m in zip(ids, msk) if m == 1]
    ans_txt = tok.decode(ans_toks)
    assert "[CONFIG]" not in ans_txt and "The numeric value of" in ans_txt

    kp, kr = split_kv_retrieval_pair(rng, max_bytes=900)
    kids, kmsk = encode_masked_pair(tok, kp, kr)
    assert sum(kmsk) > 3 and "assert" in tok.decode([t for t, m in zip(kids, kmsk) if m == 1])


def test_masked_loss_and_ssmax_gradient_flow():
    vb = np.zeros((256, 16), dtype=np.int32)
    cfg = FairHybridConfig(
        name="tiny-m71b-test", vocab_size=256, max_token_bytes=16, d_char=8, char_hidden=32,
        id_rank=32, d_model=64, n_heads=4, n_kv_heads=2, d_ffn=128, swa_window=16, seq_len=64, use_checkpoint=False,
    )
    m = BReCDM6LV250MModel(cfg, vb, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=16, engram_d_emb_head=8,
                           engram_bigram_sizes=(127, 113, 109, 107), engram_trigram_sizes=(251, 241, 239, 233))
    mx.eval(m.parameters())
    x = mx.array(np.random.default_rng(7).integers(1, 255, size=(2, 64), dtype=np.int32), dtype=mx.int32)
    msk = mx.zeros((2, 64), dtype=mx.uint8)
    msk[:, 52:] = 1

    vg = nn.value_and_grad(m, lambda mod, xi, mi: compute_masked_sft_loss(mod, xi, mi, use_checkpoint=False))
    (loss, ce), grads = vg(m, x, msk)
    mx.eval(loss, ce, grads)
    assert np.isfinite(float(loss.item()))
    assert "global_2" in grads and "ssmax_s" in grads["global_2"]
    assert float(mx.sum(mx.abs(grads["global_2"]["ssmax_s"])).item()) > 0.0
    g_zero = _zero_ssmax_grads(grads)
    assert float(mx.sum(mx.abs(g_zero["global_2"]["ssmax_s"])).item()) == 0.0
