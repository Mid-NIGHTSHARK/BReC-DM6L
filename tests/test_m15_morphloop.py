from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop import (
    MorphLoopConfig,
    MorphLoopModel,
    generate_morphloop_kv_cached,
    step_morphloop_kv,
)
try:
    from scripts.run_m15_morphloop import build_morphloop_trainer
except ModuleNotFoundError:
    from run_m15_morphloop import build_morphloop_trainer


def _build_toy_tok():
    corpus = (
        "The history of science shows that experimental results matter.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_morphloop_7m_param_budget_abacus_and_strict_causality():
    print("\n=== M15 TEST 1: MorphLoop-SWA-7M Param Budget (~6.66M), Abacus Digit-Run, & 0.00e+00 Causality ===")
    mx.random.seed(7)
    tok = _build_toy_tok()
    vb_toy, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)

    cfg = MorphLoopConfig()
    vb_full = np.full((cfg.vocab_size, cfg.max_token_bytes), 256, dtype=np.int32)
    vb_full[: len(vb_toy)] = vb_toy
    m = MorphLoopModel(cfg, vb_full)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(f"  Params: total={p_tot:.2f}M | char_head={pc['char_head']/1e6:.2f}M | core4blk={pc['core']/1e6:.2f}M | abacus={pc['abacus']/1e3:.1f}K | mtp={pc['mtp']/1e6:.2f}M")
    assert 6.4 <= p_tot <= 7.0

    # Verify exact causal digit-run counter on ADD 4829 + 7395
    add_ids = mx.array([tok.encode("ADD 4829 + 7395 = 12224\n").ids], dtype=mx.int32)
    runs = m.compute_causal_digit_runs(add_ids)[0].tolist()
    print(f"  ADD digit_runs: {runs}")
    assert [1, 2, 3, 4] in [runs[i : i + 4] for i in range(len(runs) - 3)]
    assert [1, 2, 3, 4, 5] in [runs[i : i + 5] for i in range(len(runs) - 4)]

    # Verify strict causality with random digit shift & SWA
    x1 = mx.random.randint(0, len(vb_toy), (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, len(vb_toy), (2, 16), dtype=mx.int32)], axis=1)
    sh = mx.array([[3], [5]], dtype=mx.int32)
    y1 = m(x1, digit_shift=sh)
    y2 = m(x2, digit_shift=sh)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_swa_ring_plus_pinned_global_kv_exact_parity_past_window():
    print("\n=== M15 TEST 2: Incremental SWA Ring + Pinned Global KV Exact Parity Past Window (L=24 > W=8) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=2, mtp_heads=1,
    )
    m = MorphLoopModel(cfg, vb)
    mx.eval(m.parameters())

    # Include multi-digit numbers crossing the prefill/decode boundary to verify incremental digit_run!
    ids = tok.encode("ADD 4829 + 7395 = 12224\nADD 9182 + 1234 = ").ids[ids_slice := slice(0, 24)]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff)

    # Prefill 11 tokens (mid-number!), then decode remaining 13 tokens one by one (L=24 >> W=8!)
    h_pre, cache = step_morphloop_kv(m, e_eff, x[:, :11], cache=None, offset=0)
    parts = [h_pre @ e_eff.T]
    for t in range(11, x.shape[1]):
        h_t, cache = step_morphloop_kv(m, e_eff, x[:, t : t + 1], cache=cache, offset=t)
        parts.append(h_t @ e_eff.T)
    inc_logits = mx.concatenate(parts, axis=1)
    mx.eval(full_logits, inc_logits)
    err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
    local_k_len = cache["prelude"][0].shape[2]
    glob_k_len = cache["global"][0].shape[2]
    print(f"  max_logit_diff={err:.2e} | local_ring_len={local_k_len} (capped at W-1=7) | global_len={glob_k_len}")
    assert err < 1e-5
    assert local_k_len == 7 and glob_k_len == x.shape[1]


def test_3_kv_cached_and_speculative_generation_bit_identical():
    print("\n=== M15 TEST 3: MorphLoop Folded E_eff, KV-Cached, & 1-Pass Speculative Bit-Identical Parity ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=2, mtp_heads=1,
    )
    m = MorphLoopModel(cfg, vb)
    mx.eval(m.parameters())

    pr = "def fibonacci(n):\n    if"
    txt_g, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
    txt_s, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=True)
    txt_kv, st_kv = generate_morphloop_kv_cached(m, tok, pr, max_new_bytes=48)
    print(f"  greedy==spec: {txt_g == txt_s} | greedy==kv_cached: {txt_g == txt_kv} | kv_kb={st_kv['kv_fp16_kb']}")
    assert txt_g == txt_s and txt_g == txt_kv


def test_4_compiled_muon_trains_morphloop_and_updates_loop_gates():
    print("\n=== M15 TEST 4: Compiled Muon+AdamW Trains MorphLoop, Abacus, & Loop Gates Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=2, mtp_heads=1,
    )
    m = MorphLoopModel(cfg, vb)
    mx.eval(m.parameters())
    ab_before = np.asarray(m.abacus_emb.weight).copy()

    opt, c_grad, c_apply = build_morphloop_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("ADD 4829 + 7395 = 12224\ndef fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    sh = mx.array([[0], [4]], dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        l0, bp0, g0 = c_grad(x, sh)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(x, sh)
        mx.eval(l1, bp1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    ab_delta = float(np.max(np.abs(np.asarray(m.abacus_emb.weight) - ab_before)))
    inj_g = float(m.loop_inj_gate[1].item())
    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]} | abacus_delta={ab_delta:.4f} | inj1={inj_g:+.4f}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5 and ab_delta > 1e-4
