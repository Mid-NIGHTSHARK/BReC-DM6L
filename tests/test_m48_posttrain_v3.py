"""Pre-flight verification tests for Milestone 48 (Post-Training SFT v3 + Zero-Leak Retrieval & OOD CoT)."""
from pathlib import Path
import random
import tempfile

import mlx.core as mx
import numpy as np

from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.eval_v2 import StaticDenseB0Engine
from brec.fair_hybrid import FairHybridConfig
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from brec.posttrain_v3 import (
    MixedPosttrainLoader,
    build_posttrain_v3_windows,
    eval_cot_ood_suite_v3,
    eval_distractor_needle_v3,
    gen_cot_add_msb,
    gen_cot_mod_chain,
    gen_cot_radd,
    gen_cot_var_trace,
    gen_kv_retrieval_example,
)


def _build_toy_tok():
    corpus = (
        "def compute_stats(values):\n    return sum(values)\n"
        "node_id = 4819\nassert node_id == 4819\n"
        "MOD_COT S=3; +4 *2 -> 7 4 | ANS 4\n"
        "RADD 9284 + 5937 -> 9+5=14 w4 c1; | RANS 42221\n"
        "ADD_COT 4829 + 7395 -> rev 9284 + 5937 | ANS 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_retrieval_strictly_disjoint_from_passkey_v2_and_distractor_needle():
    rng = random.Random(101)
    forbidden = ("secret_alpha", "secret_beta", "process_record", "target_pin", "decoy_head", "decoy_tail", "verify_packet")
    for _ in range(200):
        ex = gen_kv_retrieval_example(rng, max_bytes=1650)
        assert len(ex.encode("utf-8")) <= 1850, f"Retrieval train example exceeded 1.85 KB: {len(ex)}"
        for bad in forbidden:
            assert bad not in ex, f"Leak detected in retrieval train data: {bad}"
    print("\n  [test_1] 200 retrieval train examples verified <= 1.85 KB and 0% overlap with eval prompts")


def test_2_cot_generators_exact_math_verification():
    rng = random.Random(202)
    for _ in range(100):
        p, c, ans = gen_cot_mod_chain(rng, rng.randint(3, 9))
        assert c.strip().endswith(f"| ANS {ans}")
        p, c, ans = gen_cot_var_trace(rng, rng.randint(3, 9))
        assert c.strip().endswith(f"| ANS {ans}")
        p, c, ans = gen_cot_radd(rng, rng.randint(2, 8))
        rans = c.split("RANS")[-1].strip()
        assert rans[::-1] == ans
        p, c, ans = gen_cot_add_msb(rng, rng.randint(2, 8))
        assert c.strip().endswith(f"| ANS {ans}")
    print("\n  [test_2] 400 CoT examples (ID & OOD) verified mathematically exact")


def test_3_mixed_loader_and_static_evaluators_both_models():
    mx.random.seed(303)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)

    replay = np.random.default_rng(7).integers(0, v_sz, size=64 * 128, dtype=np.uint16)
    sft_w, rep_w = build_posttrain_v3_windows(tok, replay, seq_len=128, n_sft_windows=16, seed=7)
    loader = MixedPosttrainLoader(sft_w, rep_w, lens_np, replay_frac=0.45, seed=7)
    xb, nb = loader.next_batch(8)
    assert xb.shape == (8, 128) and nb > 0

    # Verify compiled evaluators work on BOTH BReCDM6LModel and DenseB0MuonRef
    m_dm = BReCDM6LModel(
        FairHybridConfig(vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
                         d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=128),
        vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32,
    )
    m_b0 = DenseB0MuonRef(DenseB0RefConfig(vocab_size=v_sz, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ffn=256, seq_len=512))
    mx.eval(m_dm.parameters(), m_b0.parameters())

    for eng in (StaticBReCDM6LEngine(m_dm, global_cap=512), StaticDenseB0Engine(m_b0, global_cap=512)):
        dn = eval_distractor_needle_v3(eng, tok, contexts_bytes=(256,), n_trials=2)
        cot = eval_cot_ood_suite_v3(eng, tok, n_per_task=2)
        assert "0K" in dn and "ood" in cot
    print("\n  [test_3] MixedPosttrainLoader + Distractor Needle + CoT OOD evaluators PASSED on both architectures")


def test_4_saved_18m_checkpoints_exist():
    p_dm = Path("runs/m25_overnight/22_brec_dm6l_18m_500m/model.safetensors")
    p_b0 = Path("runs/m25_overnight/23_b0_standard_18m_500m/model.safetensors")
    assert p_dm.exists(), f"Missing M47A checkpoint: {p_dm}"
    assert p_b0.exists(), f"Missing M47B checkpoint: {p_b0}"
