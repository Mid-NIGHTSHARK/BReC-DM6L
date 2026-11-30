from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config, make_v14_7m_config
from brec.morphloop_v15_r6_lab import (
    BReCV15AGARLoopReplaceModel,
    BReCV15BGARLoopCodaModel,
    BReCV15CLT2LoopKDAModel,
    GroupwiseDepthAttnRes,
    LoopKDACanonBlock,
)
from brec.normuon import NorMuon
from scripts.run_m38_v15_r6_lab import make_m38_normuon_filter


def _build_toy_tok():
    corpus = (
        "def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_groupwise_arloop_routing_and_lt2_loop_kda_exact_wy_parity():
    print("\n=== M38 TEST 1: Groupwise ARLoop Softmax Depth Routing & LT2 LoopKDACanonBlock Exact WY Parity (<1e-4) ===")
    mx.random.seed(5)
    gar = GroupwiseDepthAttnRes(d_model=64, n_groups=8, n_stages=3)
    sources = [mx.random.normal((2, 12, 64)) for _ in range(4)]
    out_st = gar(sources, stage_idx=5)  # tests stage_idx clamping for R=4+ extrapolation!
    mx.eval(out_st)
    assert out_st.shape == (2, 12, 64) and mx.all(mx.isfinite(out_st)).item()

    blk = LoopKDACanonBlock(d_model=64, d_ffn=128, n_heads=4, d_head=16, resid_scale=1.0 / 3.0)
    blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.1
    blk.kda.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.5
    mx.eval(blk.parameters())

    x = mx.random.normal((2, 39, 64))
    y_c = blk(x)
    y_r = blk.forward_recurrent_ref(x)
    mx.eval(y_c, y_r)
    diff = float(mx.max(mx.abs(y_c - y_r)).item())
    print(f"  GroupwiseARLoop clamp OK | LT2 LoopKDACanonBlock (L=39, C=16) max_diff={diff:.2e}")
    assert diff < 1e-4


def test_2_all_m38_labs_budgets_zero_dim_causality_ckpt_and_zero_normuon_leak():
    print("\n=== M38 TEST 2: All 3 Labs — Budgets, 0-Dim Guard, 0.00e+00 Causality, Ckpt Parity, & Zero Filter Leaks ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    vb_7m = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    flt7 = make_m38_normuon_filter(8192)
    x1 = mx.random.randint(0, tok.get_vocab_size(), (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, tok.get_vocab_size(), (2, 20), dtype=mx.int32)], axis=1)

    for name, fn in [
        ("A_garloop_replace", lambda c, v: BReCV15AGARLoopReplaceModel(c, v, n_groups=8)),
        ("B_garloop_coda", lambda c, v: BReCV15BGARLoopCodaModel(c, v, n_groups=8)),
        ("C_lt2_loop_kda", lambda c, v: BReCV15CLT2LoopKDAModel(c, v, kda_heads=6, kda_d_head=32)),
    ]:
        m7 = fn(make_v14_7m_config(), vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
        bad = [k for k, v in tree_flatten(m7.trainable_parameters()) if flt7(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "arloop_", "sink"))]
        assert not bad, f"{name} leaked into NorMuon: {bad}"

        cs = MorphLoopV14Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
        )
        m = BReCV15CLT2LoopKDAModel(cs, vb, kda_heads=4, kda_d_head=16) if name == "C_lt2_loop_kda" else fn(cs, vb)
        if hasattr(m, "fg2_branch"):
            m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        mx.eval(m.parameters())

        y1, y2 = m(x1, n_loops_override=3, use_checkpoint=False), m(x2, n_loops_override=3, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())

        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=3, use_checkpoint=False)[0])(m, x1)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=3, use_checkpoint=True)[0])(m, x1)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        print(f"  [{name:17s}] 7M_params={p7/1e6:.2f}M | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 6.70 <= p7 / 1e6 <= 7.20 and leak < 1e-5 and gdiff < 1e-4


def test_3_all_m38_labs_depth_r1_to_r4_sweep():
    print("\n=== M38 TEST 3: Smooth R=1..4 Depth Extrapolation Sweep Across All 3 Labs ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cs = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    x = mx.random.randint(0, cs.vocab_size, (1, 24), dtype=mx.int32)
    for name, m in [
        ("A_garloop_replace", BReCV15AGARLoopReplaceModel(cs, vb, n_groups=8)),
        ("B_garloop_coda", BReCV15BGARLoopCodaModel(cs, vb, n_groups=8)),
        ("C_lt2_loop_kda", BReCV15CLT2LoopKDAModel(cs, vb, kda_heads=4, kda_d_head=16)),
    ]:
        for r in (1, 2, 3, 4):
            y = m(x, n_loops_override=r, use_checkpoint=False)
            mx.eval(y)
            assert mx.all(mx.isfinite(y)).item(), f"{name} non-finite at R={r}"
    print("  All 3 labs finite across R=1, 2, 3, 4.")


def test_4_all_m38_labs_compiled_amp_convergence():
    print("\n=== M38 TEST 4: All 3 Labs Compiled FP32-Master AMP Convergence ===")
    mx.random.seed(19)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:48]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    flt = make_m38_normuon_filter(cfg.vocab_size)

    for name, m in [
        ("A_garloop_replace", BReCV15AGARLoopReplaceModel(cfg, vb, n_groups=8)),
        ("B_garloop_coda", BReCV15BGARLoopCodaModel(cfg, vb, n_groups=8)),
        ("C_lt2_loop_kda", BReCV15CLT2LoopKDAModel(cfg, vb, kda_heads=4, kda_d_head=16)),
    ]:
        mp = to_fp32(m.trainable_parameters())
        mx.eval(mp)
        m.set_dtype(mx.bfloat16)
        m.update(to_bf16(mp))
        mx.eval(m.parameters())

        opt = optim.MultiOptimizer(
            [NorMuon(learning_rate=2e-3, weight_decay=0.05), optim.AdamW(learning_rate=1.2e-3, weight_decay=0.1)],
            [flt],
        )
        opt.init(mp)
        mx.eval(opt.state)

        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=3, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        def apply_fn(master_p, g):
            g, gn = optim.clip_grad_norm(g, 1.0)
            nm = opt.apply_gradients(g, master_p)
            m.update(to_bf16(nm))
            return nm, gn
        c_apply = mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])

        bpbs = []
        for _ in range(5):
            l_v, b_v, g_v = c_grad(x); mx.eval(l_v, b_v, g_v)
            mp, gn = c_apply(mp, to_fp32(g_v)); mx.eval(mp, m.state, opt.state, gn)
            bpbs.append(round(float(b_v.item()), 3))
        print(f"  [{name:17s}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
