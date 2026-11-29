from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_ada_v2 import (
    MorphLoopAdaV2Config,
    MorphLoopAdaV2Model,
    StaticMorphLoopV2Engine,
)
from scripts.run_m20_morphloop_ada_v2 import build_ada_v2_trainer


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


def test_1_morphloop_ada_v2_budget_and_strict_causality():
    print("\n=== M20 TEST 1: MorphLoop-Ada-v2-7M Budget (~6.66M) & 0.00e+00 Strict Causality ===")
    mx.random.seed(7)
    cfg = MorphLoopAdaV2Config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopAdaV2Model(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | CharHead={pc['char_head']/1e6:.2f}M | Core={pc['core']/1e6:.2f}M | Halt={pc['halt']/1e3:.2f}K")
    assert 6.5 <= pc["total"] / 1e6 <= 6.9

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1), m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    print(f"  Depth-2 Global KV causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_compiled_depth2_global_ring_kv_exact_parity():
    print("\n=== M20 TEST 2: Compiled Depth-2 Global + Circular Ring KV Parity (L=24 > W=8) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3,
    )
    m = MorphLoopAdaV2Model(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff, n_loops_override=3)

    for pre_len in (5, 10):
        eng = StaticMorphLoopV2Engine(m, global_cap=32)
        logits_pre, state = eng.prefill(x[:, :pre_len])
        parts = [logits_pre[0]]
        for t in range(pre_len, x.shape[1]):
            lt, r_used = eng.decode_one(int(ids[t]), state, exit_thresh=1.0)
            assert r_used == 3
            parts.append(lt[None, :])
        inc_logits = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_logits, inc_logits)
        err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  [prefill T={pre_len:2d}, W=8, L=24] Depth-2 Global + Ring max_logit_diff = {err:.2e}")
        assert err < 1e-5

    pr = "def fibonacci(n):\n    if"
    txt_ref, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
    eng2 = StaticMorphLoopV2Engine(m, global_cap=64)
    txt_eng, st_eng = eng2.generate_greedy(tok, pr, max_new_bytes=48, exit_thresh=1.0)
    print(f"  greedy_ref == fused_r3: {txt_ref == txt_eng} | kv_kb={st_eng['kv_fp16_kb']}")
    assert txt_ref == txt_eng


def test_3_fused_r2_and_adaptive_early_exit_with_kv_carry():
    print("\n=== M20 TEST 3: Sync-Free Fused R=2 Kernel & Adaptive Exit Loop Reduction ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3,
    )
    m = MorphLoopAdaV2Model(cfg, vb)
    mx.eval(m.parameters())
    eng = StaticMorphLoopV2Engine(m, global_cap=64)
    pr = "def fibonacci(n):\n    if n <= 1:\n        return"

    _, s_r3 = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=1.0)
    _, s_r2 = eng.generate_greedy(tok, pr, max_new_bytes=40, fast_r2=True)
    _, s_mid = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=0.50)
    _, s_fast = eng.generate_greedy(tok, pr, max_new_bytes=40, exit_thresh=0.0)
    print(f"  avg_loops: R=3 -> {s_r3['avg_loops']:.2f} | Fused R=2 -> {s_r2['avg_loops']:.2f} | thresh=0.5 -> {s_mid['avg_loops']:.2f} | thresh=0.0 -> {s_fast['avg_loops']:.2f}")
    assert s_r3["avg_loops"] == 3.0 and s_r2["avg_loops"] == 2.0 and s_fast["avg_loops"] == 1.0 and s_mid["avg_loops"] < 3.0


def test_4_compiled_muon_trains_depth2_global_and_rebalanced_anytime():
    print("\n=== M20 TEST 4: Compiled Muon Trains Depth-2 Global KV + Rebalanced Anytime Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopAdaV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3,
    )
    m = MorphLoopAdaV2Model(cfg, vb)
    mx.eval(m.parameters())
    halt_w0 = np.asarray(m.halt_head.weight).copy()

    opt, c_grad, c_apply = build_ada_v2_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3, min_lr_ratio=0.1, muon_wd=0.05
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 4, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        l0, bp0, g0 = c_grad(x)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(x)
        mx.eval(l1, bp1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    halt_delta = float(np.max(np.abs(np.asarray(m.halt_head.weight) - halt_w0)))
    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]} | halt_delta={halt_delta:.4f}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5 and halt_delta > 1e-4
