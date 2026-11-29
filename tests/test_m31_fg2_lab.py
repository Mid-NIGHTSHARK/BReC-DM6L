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
from brec.morphloop_v13 import MorphLoopV13Config
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14_fg2_lab import (
    DecoupledFG2DeltaPlusBranch,
    MorphLoopV14DualFG2Model,
    MorphLoopV14FG2PlusModel,
)
from brec.morphloop_v14_lab import MorphLoopV14BHybridFG2Model
from brec.normuon import NorMuon
from scripts.run_m31_fg2_lab import make_m31_normuon_filter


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


def test_1_householder_fg2_plus_exact_wy_parity_in_negative_eigenvalue_regime():
    print("\n=== M31 TEST 1: Householder FG2-GDN++ Exact WY Parity (<1e-4) With beta_k ~= 1.76 (Negative Eigenvalues!) ===")
    mx.random.seed(5)
    branch = DecoupledFG2DeltaPlusBranch(d_model=64, n_heads=4, d_head=16, chunk_size=32)
    # Stress-test deep inside Householder reflection regime: 2*sigmoid(+2.0) ~= 1.76!
    branch.fg2_gate_bk.bias = mx.full((4,), 2.0)
    branch.fg2_conv_q.w = mx.random.normal((4, 64)) * 0.1
    branch.fg2_conv_k.w = mx.random.normal((4, 64)) * 0.1
    branch.fg2_conv_v.w = mx.random.normal((4, 64)) * 0.1
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.05
    mx.eval(branch.parameters())

    # Non-multiple length L=70 crossing 2 full C=32 chunks + 6 trailing tokens
    x = mx.random.normal((2, 70, 64))
    y_chunk = branch(x)
    y_rec = branch.forward_recurrent_ref(x)
    mx.eval(y_chunk, y_rec)
    diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())
    print(f"  Householder (beta_k~=1.76, QKV Conv-k4, SiLU OutGate, L=70) max_diff = {diff:.2e}")
    assert diff < 1e-4


def test_2_all_m31_labs_budgets_zero_dim_causality_ckpt_and_step0_grads():
    print("\n=== M31 TEST 2: All 3 Labs — Budgets, 0-Dim Guard, 0.00e+00 Causality, Ckpt Parity, & Non-Zero Step-0 Grads ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg_small = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    cfg_7m = MorphLoopV13Config()
    vb_7m = np.random.randint(32, 122, (cfg_7m.vocab_size, 16), dtype=np.int32)

    x1 = mx.random.randint(0, cfg_small.vocab_size, (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, cfg_small.vocab_size, (2, 20), dtype=mx.int32)], axis=1)

    specs = [
        ("A_fg2_plus", lambda c, v: MorphLoopV14FG2PlusModel(c, v), 3),
        ("B_dual_fg2", lambda c, v: MorphLoopV14DualFG2Model(c, v), 3),
        ("C_native_r2", lambda c, v: MorphLoopV14BHybridFG2Model(c, v), 2),
    ]
    for name, fn, n_r in specs:
        c7 = MorphLoopV13Config(n_loops=n_r)
        m7 = fn(c7, vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))

        cs = MorphLoopV13Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, n_loops=n_r,
        )
        m = fn(cs, vb)
        # Check Step-0 gradient into o_proj even with zero-init o_proj (verifies bias=1.0 out_gate!)
        if name == "A_fg2_plus":
            _, g0 = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=False)[0])(m, x1)
            mx.eval(g0)
            g0_d = dict(tree_flatten(g0))
            assert float(mx.max(mx.abs(g0_d["fg2_branch.o_proj.weight"])).item()) > 1e-6, "Dead Step-0 grad on fg2_plus o_proj!"

        # Activate output projections & convs to stress-test strict causality through every tap
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if hasattr(m.fg2_branch, "fg2_conv_q"):
            m.fg2_branch.fg2_conv_q.w = mx.random.normal(m.fg2_branch.fg2_conv_q.w.shape) * 0.1
            m.fg2_branch.fg2_conv_k.w = mx.random.normal(m.fg2_branch.fg2_conv_k.w.shape) * 0.1
        if hasattr(m, "fg2_coda"):
            m.fg2_coda.o_proj.weight = mx.random.normal(m.fg2_coda.o_proj.weight.shape) * 0.05
        mx.eval(m.parameters())

        y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())

        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=False)[0])(m, x1)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=True)[0])(m, x1)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        print(f"  [{name:11s}] 7M_params={p7/1e6:.2f}M (R={n_r}) | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 6.95 <= p7 / 1e6 <= 7.40 and leak < 1e-5 and gdiff < 1e-4


def test_3_m31_normuon_filter_has_zero_conv_or_gate_leaks():
    print("\n=== M31 TEST 3: Zero Leak of fg2_conv / fg2_gate / canon / emb / sink Into NorMuon ===")
    cfg = MorphLoopV13Config()
    vb = np.random.randint(32, 122, (cfg.vocab_size, 16), dtype=np.int32)
    m = MorphLoopV14FG2PlusModel(cfg, vb)
    flt = make_m31_normuon_filter(cfg.vocab_size)
    flat = tree_flatten(m.trainable_parameters())
    bad = [k for k, v in flat if flt(k, v) and any(t in k.lower() for t in ("emb", "canon", "conv", "fg2_gate", "sink"))]
    in_nm = [k for k, v in flat if flt(k, v) and "fg2_branch" in k]
    print(f"  FG2++ tensors routed to NorMuon: {in_nm} | leaks={bad}")
    assert not bad and "fg2_branch.fg2_out_gate.weight" in in_nm


def test_4_all_m31_labs_compiled_amp_convergence():
    print("\n=== M31 TEST 4: All 3 Labs Compiled FP32-Master AMP Convergence (Including Native R=2) ===")
    mx.random.seed(19)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:48]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    flt = make_m31_normuon_filter(tok.get_vocab_size())

    for name, fn, n_r in [
        ("A_fg2_plus", lambda c, v: MorphLoopV14FG2PlusModel(c, v), 3),
        ("B_dual_fg2", lambda c, v: MorphLoopV14DualFG2Model(c, v), 3),
        ("C_native_r2", lambda c, v: MorphLoopV14BHybridFG2Model(c, v), 2),
    ]:
        cfg = MorphLoopV13Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, n_loops=n_r,
        )
        m = fn(cfg, vb)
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

        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=n_r, use_checkpoint=True)[:2])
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
        print(f"  [{name:11s}, R={n_r}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
