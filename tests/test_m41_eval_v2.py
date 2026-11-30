"""Pre-flight verification tests for Milestone 41 calibrated eval_v2 suite."""
from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.brec_v14 import BReCV14Model, StaticBReCV14Engine
from brec.eval_v2 import (
    LoopCDWrapperV2,
    StaticDenseB0Engine,
    bench_compiled_decode_v2,
    eval_matched_long_context_v2,
    eval_passkey_v2,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v14 import MorphLoopV14Config
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig


def _build_toy_tok():
    corpus = (
        "def process_record(items):\n    return sum(items)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 123 + 456 = 579\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_static_dense_b0_engine_exact_parity():
    mx.random.seed(7)
    cfg = DenseB0RefConfig(vocab_size=512, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ffn=256, seq_len=128)
    model = DenseB0MuonRef(cfg)
    mx.eval(model.parameters())

    eng = StaticDenseB0Engine(model, global_cap=64)
    ids = mx.random.randint(0, 512, (1, 24), dtype=mx.int32)
    full_logits = model(ids)
    mx.eval(full_logits)

    lp, st = eng.prefill(ids[:, :10])
    max_diff = float(mx.max(mx.abs(lp[0, -1, :] - full_logits[0, 9, :])).item())
    for t in range(10, 24):
        lt = eng.decode_one(int(ids[0, t].item()), st)
        d = float(mx.max(mx.abs(lt - full_logits[0, t, :])).item())
        max_diff = max(max_diff, d)
    print(f"\n  [StaticDenseB0Engine FP32 parity prefill=10->24] max_logit_diff={max_diff:.2e}")
    assert max_diff < 1e-4, f"StaticDenseB0Engine parity failed: {max_diff}"

    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    eng_bf = StaticDenseB0Engine(model, global_cap=64)
    full_bf = model(ids)
    lp_b, st_b = eng_bf.prefill(ids[:, :10])
    max_bf = float(mx.max(mx.abs(lp_b[0, -1, :].astype(mx.float32) - full_bf[0, 9, :].astype(mx.float32))).item())
    for t in range(10, 24):
        lt_b = eng_bf.decode_one(int(ids[0, t].item()), st_b)
        max_bf = max(max_bf, float(mx.max(mx.abs(lt_b.astype(mx.float32) - full_bf[0, t, :].astype(mx.float32))).item()))
    print(f"  [StaticDenseB0Engine BF16 parity prefill=10->24] max_logit_diff={max_bf:.2e}")
    assert max_bf < 2e-2, f"StaticDenseB0Engine BF16 parity failed: {max_bf}"


def test_2_loopcd_v2_no_generate_bypass():
    mx.random.seed(11)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    cfg = MorphLoopV14Config(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, seq_len=64
    )
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    model = BReCV14Model(cfg, vb_np)
    mx.eval(model.parameters())

    w_base = LoopCDWrapperV2(model, n_loops=3, mode="base", omega=0.0)
    w_cd = LoopCDWrapperV2(model, n_loops=3, mode="hidden", omega=0.50)

    x = mx.random.randint(0, v_sz, (1, 16), dtype=mx.int32)
    z0 = w_base(x)
    z1 = w_cd(x)
    diff = float(mx.max(mx.abs(z0 - z1)).item())
    print(f"\n  [LoopCDWrapperV2 logit shift omega=0.50] max_diff={diff:.4f}")
    assert diff > 1e-4, "LoopCD hidden guidance had no effect!"

    w_cd.call_count = 0
    _ = w_cd.generate("ADD 12 + 34 =", tok, max_new_bytes=6)
    print(f"  [LoopCDWrapperV2 generate() call_count] {w_cd.call_count}")
    assert w_cd.call_count > 0, "LoopCDWrapperV2.generate() bypassed __call__()!"


def test_3_matched_long_context_and_passkey_v2():
    mx.random.seed(19)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    shard = np.random.default_rng(0).integers(0, v_sz, size=64 * 4 * 16, dtype=np.uint16)

    # Dense B0 check
    cfg_b0 = DenseB0RefConfig(vocab_size=v_sz, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ffn=256, seq_len=512)
    m_b0 = DenseB0MuonRef(cfg_b0)
    mx.eval(m_b0.parameters())
    lc_b0 = eval_matched_long_context_v2(m_b0, shard, shard, lens_mx, base_seq_len=16, n_8k_seqs=4)
    assert lc_b0["matched_slice"]["2K"]["code_seqs"] == 16
    assert lc_b0["matched_slice"]["4K"]["code_seqs"] == 8
    assert lc_b0["matched_slice"]["8K"]["code_seqs"] == 4
    eng_b0 = StaticDenseB0Engine(m_b0, global_cap=1024)
    pk_b0 = eval_passkey_v2(m_b0, tok, lens_mx, engine=eng_b0, contexts_bytes=(256,), n_trials=4, n_loops=1)
    assert pk_b0["0K"]["prefix_aligned_frac"] == 1.0
    dec_b0 = bench_compiled_decode_v2(eng_b0, tok, "def process_record(items):\n", n_tokens=16, n_loops=1, warmup_tokens=4)
    assert dec_b0["tok_per_sec"] > 0

    # BReCV14 check
    cfg_v14 = MorphLoopV14Config(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, seq_len=64
    )
    m_v14 = BReCV14Model(cfg_v14, vb_np)
    mx.eval(m_v14.parameters())
    lc_v14 = eval_matched_long_context_v2(m_v14, shard, shard, lens_mx, base_seq_len=16, n_8k_seqs=4, n_loops_override=3)
    assert lc_v14["matched_slice"]["8K"]["code_seqs"] == 4
    eng_v14 = StaticBReCV14Engine(m_v14, global_cap=1024)
    pk_v14 = eval_passkey_v2(m_v14, tok, lens_mx, engine=eng_v14, contexts_bytes=(256,), n_trials=4, n_loops=3)
    assert pk_v14["0K"]["prefix_aligned_frac"] == 1.0
    dec_v14 = bench_compiled_decode_v2(eng_v14, tok, "def process_record(items):\n", n_tokens=16, n_loops=3, warmup_tokens=4)
    assert dec_v14["tok_per_sec"] > 0
    print(f"\n  [eval_v2 B0 & BReCV14] B0_pk_bpb={pk_b0['0K']['digit_bpb']} | v14_pk_bpb={pk_v14['0K']['digit_bpb']}")
