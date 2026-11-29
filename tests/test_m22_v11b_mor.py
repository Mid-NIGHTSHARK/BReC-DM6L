from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v11b_mor import (
    MorphLoopMoRConfig,
    MorphLoopMoRModel,
    RecursionWiseMoREngine,
)
from scripts.run_m22_v11b_mor import build_mor_trainer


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


def test_1_mor_budget_active_flops_and_strict_causality():
    print("\n=== M22 TEST 1: BReC-v11b MoR Budget (~6.81M | ~7.7M Active) & 0.00e+00 Strict Causality ===")
    mx.random.seed(7)
    cfg = MorphLoopMoRConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopMoRModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | ActiveCore/Tok={pc['active_core_per_tok']/1e6:.2f}M | Routers={pc['routers']/1e3:.2f}K")
    assert 6.6 <= pc["total"] / 1e6 <= 7.0 and pc["active_core_per_tok"] / 1e6 < 8.0

    # Verify strict causality BOTH under packed capacity (cap_r2=0.60, cap_r3=0.35) AND full capacity
    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    for fc in (False, True):
        y1, y2 = m(x1, use_checkpoint=False, full_capacity=fc), m(x2, use_checkpoint=False, full_capacity=fc)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
        print(f"  [full_capacity={str(fc):5s}] MoR causality_leak = {leak:.2e}")
        assert leak < 1e-5


def test_2_mor_checkpoint_gradient_parity_and_router_grads():
    print("\n=== M22 TEST 2: MoR mx.checkpoint Exact Gradient Parity (< 1e-4) & Router Grad Flow ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    m = MorphLoopMoRModel(cfg, vb)
    mx.eval(m.parameters())
    x = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m, x)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m, x)
    mx.eval(l_no, g_no, l_ck, g_ck)

    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    max_diff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    r1_g = float(mx.max(mx.abs(d_ck["router1.weight"])).item())
    r2_g = float(mx.max(mx.abs(d_ck["router2.weight"])).item())
    print(f"  loss_diff={abs(float(l_no.item()) - float(l_ck.item())):.2e} | max_grad_diff={max_diff:.2e} | r1_g={r1_g:.3e} | r2_g={r2_g:.3e}")
    assert max_diff < 1e-4 and r1_g > 0.0 and r2_g > 0.0


def test_3_recursion_wise_kv_exact_parity_past_window():
    print("\n=== M22 TEST 3: Recursion-Wise MoR KV Engine Exact Parity Past Window (L=28 > W=8) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8,
    )
    m = MorphLoopMoRModel(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:28]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff, use_checkpoint=False, full_capacity=True)

    for pre_len in (6, 12):
        eng = RecursionWiseMoREngine(m, global_cap=64)
        logits_pre, state = eng.prefill(x[:, :pre_len])
        parts = [logits_pre[0]]
        loops = []
        for t in range(pre_len, x.shape[1]):
            lt, ru = eng.decode_one(int(ids[t]), state)
            parts.append(lt[None, :])
            loops.append(ru)
        inc_logits = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_logits, inc_logits)
        err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
        print(f"  [prefill T={pre_len:2d}, W=8, L=28] Recursion-Wise KV max_logit_diff={err:.2e} | avg_R={np.mean(loops):.2f}")
        assert err < 1e-5


def test_4_compiled_muon_trains_causal_mor_cleanly():
    print("\n=== M22 TEST 4: Compiled Muon+AdamW Trains Causal MoR with mx.checkpoint=True ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, use_checkpoint=True,
    )
    m = MorphLoopMoRModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_mor_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        l0, bp0, f20, f30, g0 = c_grad(x)
        mx.eval(l0, bp0, f20, f30, g0)
        l1, bp1, f21, f31, g1 = c_grad(x)
        mx.eval(l1, bp1, f21, f31, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5
