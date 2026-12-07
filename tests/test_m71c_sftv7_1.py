"""Strict anti-contamination & assistant-masking preflight for Milestone 71C (SFT v7.1)."""
import random
from tokenizers import Tokenizer

from brec.eval_untargeted import _RULER_CODENAMES, _RULER_FILLER, _VT_VARS
from brec.posttrain_v4_qa import _EVAL_DOC_FILLER, _EVAL_DOC_KEYS
from scripts.run_m71b_91m_sftv7 import encode_masked_pair
from scripts.run_m71c_91m_sftv7_1 import (
    _DIVERSE_FILLER,
    _DIVERSE_KEYS,
    _PTR_VARS,
    gen_diverse_doc_qa_pair,
    gen_train_pointer_chain_pair,
)


def test_zero_contamination_against_ruler_and_eval_docqa():
    assert set(_DIVERSE_KEYS).isdisjoint(_RULER_CODENAMES)
    assert set(_DIVERSE_KEYS).isdisjoint(_EVAL_DOC_KEYS)
    assert set(_DIVERSE_FILLER).isdisjoint(_RULER_FILLER)
    assert set(_DIVERSE_FILLER).isdisjoint(_EVAL_DOC_FILLER)
    assert set(_PTR_VARS).isdisjoint(_VT_VARS)
    assert set(_PTR_VARS).isdisjoint(_RULER_CODENAMES)

    rng = random.Random(7101)
    for _ in range(40):
        p, r = gen_diverse_doc_qa_pair(rng, min_bytes=400, max_bytes=900, n_decoys=3)
        full = p + r
        for forbidden in ("Registry entry", "code is", "5-digit code", "[RECORD]", "Assign "):
            assert forbidden not in full, f"Contamination detected: {forbidden}"

    for _ in range(30):
        p, r = gen_train_pointer_chain_pair(rng, min_bytes=400, max_bytes=900, hops=2)
        full = p + r
        for forbidden in ("Assign ", "Following the assignments", "Registry entry", "[RECORD]"):
            assert forbidden not in full, f"Contamination detected: {forbidden}"


def test_diverse_and_pointer_masking_exact():
    tok = Tokenizer.from_file("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    rng = random.Random(7102)
    p1, r1 = gen_diverse_doc_qa_pair(rng, min_bytes=500, max_bytes=900, n_decoys=3)
    ids1, msk1 = encode_masked_pair(tok, p1, r1)
    ans1 = tok.decode([t for t, m in zip(ids1, msk1) if m == 1])
    assert "### User" not in ans1 and "### End" in ans1

    p2, r2 = gen_train_pointer_chain_pair(rng, min_bytes=500, max_bytes=900, hops=2)
    ids2, msk2 = encode_masked_pair(tok, p2, r2)
    ans2 = tok.decode([t for t, m in zip(ids2, msk2) if m == 1])
    assert "Trace:" in ans2 and "### End" in ans2 and "### User" not in ans2
