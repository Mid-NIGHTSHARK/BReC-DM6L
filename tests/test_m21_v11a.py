from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v11a import (
    MorphLoopV11aConfig,
    MorphLoopV11aModel,
    StaticMorphLoopV11aEngine,
)
from scripts.run_m21_v11a_nope_parcae import build_v11a_trainer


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


def test_1_v11a_budget_causality_and_r1_to_r6_stability():
    print("\n=== M21 TEST 1: BReC-v11a Param Budget (~6.81M), 0.00e+00 Causality, & R=1..6 Stability ===")
    mx.random.seed(7)
    cfg = MorphLoopV11aConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopV11aModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | CharHead={pc['char_head']/1e6:.2f}M | Core={pc['core']/1e6:.2f}M | PARCAE={pc['parcae']/1e3:.1f}K")
    assert 6.6 <= pc["total"] / 1e6 <= 7.0

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, n_loops_override=4, use_checkpoint=False), m(x2, n_loops_override=4, use_checkpoint=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    y6 = m(x1, n_loops_override=6, use_checkpoint=False)
    mx.eval(y6)
    print(f"  Global-NoPE causality_leak={leak:.2e} | R=6 finite={not bool(mx.any(mx.isnan(y6)).item())}")
    assert leak < 1e-5 and not bool(mx.any(mx.isnan(y6)).item())


def test_2_mx_checkpoint_exact_gradient_parity():
    print("\n=== M21 TEST 2: Exact Gradient Parity — mx.checkpoint=True vs False (< 1e-4) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11aConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, n_loops=3,
    )
    m = MorphLoopV11aModel(cfg, vb)
    mx.eval(m.parameters())
    x = mx.random.randint(0, cfg.vocab_size, (2, 20), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m, x)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m, x)
    mx.eval(l_no, g_no, l_ck, g_ck)

    d_no = dict(tree_flatten(g_no))
    d_ck = dict(tree_flatten(g_ck))
    max_diff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    rec_g = float(mx.max(mx.abs(d_ck["rec.inj_proj.weight"])).item())
    print(f"  loss_diff={abs(float(l_no.item()) - float(l_ck.item())):.2e} | max_grad_diff={max_diff:.2e} | inj_proj_grad={rec_g:.4e}")
    assert max_diff < 1e-4 and rec_g > 0.0


def test_3_compiled_static_ring_plus_global_nope_parity():
    print("\n=== M21 TEST 3: Compiled SWA-RoPE Ring + Depth-2 Global-NoPE KV Parity (L=24 > W=8) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11aConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3,
    )
    m = MorphLoopV11aModel(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff, use_checkpoint=False)

    for pre_len in (5, 10):
        eng = StaticMorphLoopV11aEngine(m, global_cap=32)
        logits_pre, state = eng.prefill(x[:, :pre_len])
        parts = [logits_pre[0]]
        for t in range(pre_len, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), state)[None, :])
        inc_logits = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_logits, inc_logits)
        err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  [prefill T={pre_len:2d}, W=8, L=24] Global-NoPE + Ring max_logit_diff = {err:.2e}")
        assert err < 1e-5


def test_4_compiled_muon_trains_v11a_with_checkpoint_cleanly():
    print("\n=== M21 TEST 4: Compiled Muon+AdamW Trains BReC-v11a with mx.checkpoint=True ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11aConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3, use_checkpoint=True,
    )
    m = MorphLoopV11aModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_v11a_trainer(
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
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5
