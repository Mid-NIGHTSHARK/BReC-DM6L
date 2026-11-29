from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_ada import (
    MorphLoopAdaConfig,
    MorphLoopAdaModel,
    StaticMorphLoopEngine,
)
from scripts.run_m19_morphloop_ada import build_morphloop_ada_trainer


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


def test_1_morphloop_ada_budget_causality_and_r1_to_r4():
    print("\n=== M19 TEST 1: MorphLoop-Ada-7M Budget (~6.67M), 0.00e+00 Causality, & R=1..4 ===")
    mx.random.seed(7)
    cfg = MorphLoopAdaConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopAdaModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | CharHead={pc['char_head']/1e6:.2f}M | Core={pc['core']/1e6:.2f}M | Halt={pc['halt']/1e3:.2f}K")
    assert 6.5 <= pc["total"] / 1e6 <= 6.9

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, n_loops_override=4), m(x2, n_loops_override=4)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    print(f"  R=4 causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_compiled_static_ring_kv_exact_parity_past_window():
    print("\n=== M19 TEST 2: Compiled Static Circular Ring + Bucketed Global KV Parity (L=24 > W=8) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3, max_loops=4,
    )
    m = MorphLoopAdaModel(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff, n_loops_override=3)

    # Test BOTH prefill < W (T=5) AND prefill > W (T=10) wrapping past circular ring W=8!
    for pre_len in (5, 10):
        eng = StaticMorphLoopEngine(m, global_cap=32)
        logits_pre, state = eng.prefill(x[:, :pre_len])
        parts = [logits_pre[0]]
        for t in range(pre_len, x.shape[1]):
            lt, r_used = eng.decode_one(int(ids[t]), state, exit_thresh=1.0)
            assert r_used == 3
            parts.append(lt[None, :])
        inc_logits = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_logits, inc_logits)
        err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  [prefill T={pre_len:2d}, W=8, L=24] compiled static ring max_logit_diff = {err:.2e}")
        assert err < 1e-5

    # Verify bit-identical greedy decode vs naive reference generate()
    pr = "def fibonacci(n):\n    if"
    txt_ref, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
    eng2 = StaticMorphLoopEngine(m, global_cap=64)
    txt_eng, st_eng = eng2.generate_greedy(tok, pr, max_new_bytes=48, exit_thresh=1.0)
    print(f"  greedy_ref == compiled_ring(thresh=1.0): {txt_ref == txt_eng} | kv_kb={st_eng['kv_fp16_kb']}")
    assert txt_ref == txt_eng


def test_3_adaptive_early_exit_reduces_loops_with_kv_carry():
    print("\n=== M19 TEST 3: Adaptive Early-Exit Monotonic Loop Reduction (3.0 -> <3.0 -> 1.0) & KV-Carry ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3, max_loops=4,
    )
    m = MorphLoopAdaModel(cfg, vb)
    mx.eval(m.parameters())
    eng = StaticMorphLoopEngine(m, global_cap=64)
    pr = "def fibonacci(n):\n    if n <= 1:\n        return"

    _, s_full = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=1.0)
    _, s_mid = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=0.50)
    _, s_fast = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=0.0)
    print(f"  avg_loops: thresh=1.0 -> {s_full['avg_loops']:.2f} | thresh=0.50 -> {s_mid['avg_loops']:.2f} | thresh=0.0 -> {s_fast['avg_loops']:.2f}")
    assert s_full["avg_loops"] == 3.0 and s_fast["avg_loops"] == 1.0 and s_mid["avg_loops"] < 3.0


def test_4_compiled_muon_trains_mixed_r3_r4_anytime_and_halt_head():
    print("\n=== M19 TEST 4: Compiled Muon Trains Mixed R=3/R=4 + Anytime Loss + Halt Head Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3, max_loops=4,
    )
    m = MorphLoopAdaModel(cfg, vb)
    mx.eval(m.parameters())
    halt_w0 = np.asarray(m.halt_head.weight).copy()

    opt, c_r3, c_r4, c_apply = build_morphloop_ada_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 4, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for step in range(6):
        l0, bp0, g0 = c_r3(x)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = (c_r4(x) if step % 2 == 0 else c_r3(x))
        mx.eval(l1, bp1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    halt_delta = float(np.max(np.abs(np.asarray(m.halt_head.weight) - halt_w0)))
    scales = [round(float(v), 4) for v in m.loop_step_scale.tolist()]
    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]} | halt_delta={halt_delta:.4f} | scales={scales}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5 and halt_delta > 1e-4
