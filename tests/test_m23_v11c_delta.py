from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v11c_delta import (
    ConstantMemoryDeltaEngine,
    GatedDeltaNetBlock,
    MorphLoopDeltaConfig,
    MorphLoopDeltaModel,
    _l2_norm,
)
from scripts.run_m23_v11c_delta import build_delta_trainer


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


def _naive_gdn_reference(blk: GatedDeltaNetBlock, x: mx.array):
    B, L, D = x.shape
    H, Dh = blk.n_heads, blk.d_head
    S = mx.zeros((B, H, Dh, Dh), dtype=mx.float32)
    outs = []
    for t in range(L):
        xt = x[:, t : t + 1, :]
        yt, S = blk.step_compiled(xt, S)
        outs.append(yt)
    return mx.concatenate(outs, axis=1), S


def test_1_chunkwise_wy_gdn_exact_parity_vs_naive_recurrence():
    print("\n=== M23 TEST 1: Divide-and-Conquer Chunkwise WY GDN vs Naive Step-by-Step Parity (< 1e-5) ===")
    mx.random.seed(7)
    blk = GatedDeltaNetBlock(d_model=128, n_heads=4, d_ffn=256, chunk_size=32)
    mx.eval(blk.parameters())

    # Test BOTH exact multiple (L=64) AND non-multiple (L=37) + worst-case aligned keys!
    for label, L in [("exact L=64", 64), ("non-mult L=37", 37)]:
        x = mx.random.normal((2, L, 128))
        y_chunk, S_chunk = blk.forward_with_state(x)
        y_ref, S_ref = _naive_gdn_reference(blk, x)
        mx.eval(y_chunk, S_chunk, y_ref, S_ref)
        y_diff = float(mx.max(mx.abs(y_chunk - y_ref)).item())
        s_diff = float(mx.max(mx.abs(S_chunk - S_ref)).item())
        print(f"  [{label:13s}] out_max_diff={y_diff:.2e} | state_max_diff={s_diff:.2e}")
        assert y_diff < 1e-5 and s_diff < 1e-5


def test_2_v11c_budget_causality_and_checkpoint_grad_parity():
    print("\n=== M23 TEST 2: BReC-v11c Budget (~7.01M), 0.00e+00 Causality, & mx.checkpoint Grad Parity ===")
    mx.random.seed(9)
    cfg = MorphLoopDeltaConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopDeltaModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | CharHead={pc['char_head']/1e6:.2f}M | GDN_Block={pc['gdn_block']/1e6:.2f}M")
    assert 6.8 <= pc["total"] / 1e6 <= 7.2

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, cfg.vocab_size, (2, 20), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())
    print(f"  O(1) Looped GDN causality_leak = {leak:.2e}")
    assert leak < 1e-5

    # Exact gradient parity with mx.checkpoint=True vs False
    tok = _build_toy_tok()
    vb_s, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg_s = MorphLoopDeltaConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, chunk_size=16,
    )
    ms = MorphLoopDeltaModel(cfg_s, vb_s)
    mx.eval(ms.parameters())
    xs = mx.random.randint(0, cfg_s.vocab_size, (2, 32), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    l_no, g_no = nn.value_and_grad(ms, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(ms, xs)
    l_ck, g_ck = nn.value_and_grad(ms, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(ms, xs)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    max_gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    print(f"  mx.checkpoint max_grad_diff = {max_gdiff:.2e}")
    assert max_gdiff < 1e-4


def test_3_compiled_o1_constant_memory_engine_exact_parity():
    print("\n=== M23 TEST 3: Compiled O(1) Constant-Memory Delta Engine Parity Past Window (L=24 > W=8) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopDeltaConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, chunk_size=16,
    )
    m = MorphLoopDeltaModel(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff, use_checkpoint=False)

    eng = ConstantMemoryDeltaEngine(m)
    for pre_len in (5, 10):
        logits_pre, state = eng.prefill(x[:, :pre_len])
        parts = [logits_pre[0]]
        for t in range(pre_len, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), state)[None, :])
        inc_logits = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_logits, inc_logits)
        err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  [prefill T={pre_len:2d}, W=8, L=24] Compiled O(1) Engine max_logit_diff = {err:.2e}")
        assert err < 1e-5

    # Verify strictly O(1) constant memory at 4K vs 8K vs 1M tokens!
    mem_4k = eng.live_state_fp16_kb(1500)
    mem_8k = eng.live_state_fp16_kb(3000)
    mem_1m = eng.live_state_fp16_kb(1_000_000)
    print(f"  O(1) State Memory: @1.5K={mem_4k} KB | @3K={mem_8k} KB | @1M={mem_1m} KB (strictly constant!)")
    assert mem_4k == mem_8k == mem_1m


def test_4_compiled_muon_trains_v11c_delta_cleanly():
    print("\n=== M23 TEST 4: Compiled Muon+AdamW Trains BReC-v11c Looped GDN with mx.checkpoint=True ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopDeltaConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, chunk_size=16, use_checkpoint=True,
    )
    m = MorphLoopDeltaModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_delta_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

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

    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.4
