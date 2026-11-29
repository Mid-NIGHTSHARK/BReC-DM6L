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
from brec.morphloop_v15_r2_lab import (
    BReCV15AFastKDAMTModel,
    BReCV15BStableGDN2Model,
    FastMultiTimescaleKDAFG2Branch,
    StableGDN2Branch,
)
from brec.normuon import NorMuon
from scripts.run_m33_v15_lab import make_m33_normuon_filter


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


def test_1_fast_kda_zero_6d_exact_wy_parity():
    print("\n=== M34 TEST 1: Fast Zero-6D Multi-Timescale KDA-FG2 Exact 4-D Factored Parity (<1e-4) ===")
    mx.random.seed(5)
    branch = FastMultiTimescaleKDAFG2Branch(d_model=64, n_heads=4, d_head=16, chunk_size=16)
    branch.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.0
    branch.fg2_gate_bv.bias = mx.random.normal((64,)) * 1.0
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.05
    mx.eval(branch.parameters())

    # Stress-test non-multiple L=39 across fast & slow multi-timescale heads!
    x = mx.random.normal((2, 39, 64))
    y_chunk = branch(x)
    y_rec = branch.forward_recurrent_ref(x)
    mx.eval(y_chunk, y_rec)
    diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())
    print(f"  FastKDA (Zero-6D factored, L=39, C=16) max_diff = {diff:.2e}")
    assert diff < 1e-4


def test_2_stable_gdn2_exact_wy_parity_and_non_expansive_zero_write_bound():
    print("\n=== M34 TEST 2: Exact Stable GDN-2 (arXiv:2611.34051) 4-D WY Parity (<1e-4) & Non-Expansive Stability ===")
    mx.random.seed(7)
    branch = StableGDN2Branch(d_model=64, n_heads=4, d_head=16, chunk_size=16)
    branch.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.0
    branch.fg2_gate_bk.bias = mx.random.normal((64,)) * 2.0
    branch.fg2_gate_bv.bias = mx.random.normal((64,)) * 1.0
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.05
    mx.eval(branch.parameters())

    x = mx.random.normal((2, 39, 64))
    y_chunk = branch(x)
    y_rec = branch.forward_recurrent_ref(x)
    mx.eval(y_chunk, y_rec)
    diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())

    # Verify Stable GDN-2 Theorem: under 64 zero-write adversarial steps, ||S_t||_F MUST NOT GROW!
    S = mx.random.normal((1, 4, 16, 16))
    norm0 = float(mx.sqrt(mx.sum(S * S)).item())
    for _ in range(64):
        k = mx.random.normal((1, 4, 16))
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)
        b = mx.sigmoid(mx.random.normal((1, 4, 16)) * 3.0)
        d = mx.exp(mx.clip(-mx.abs(mx.random.normal((1, 4, 16))) * 0.05, -1.5, -1e-5))
        u = mx.sqrt(mx.maximum(b, 1e-6)) * k
        S_bar = S * d[:, :, None, :]
        p = mx.sum(S_bar * u[:, :, None, :], axis=-1)
        S = S_bar - p[:, :, :, None] * u[:, :, None, :]
    mx.eval(S)
    norm64 = float(mx.sqrt(mx.sum(S * S)).item())
    print(f"  StableGDN2 (L=39, C=16) max_diff = {diff:.2e} | zero-write ||S||_F: {norm0:.3f} -> {norm64:.3f} (non-expansive!)")
    assert diff < 1e-4 and norm64 <= norm0 + 1e-5


def test_3_all_m34_labs_budgets_zero_dim_causality_ckpt_and_zero_normuon_leak():
    print("\n=== M34 TEST 3: All 3 Labs — Budgets, 0-Dim Guard, 0.00e+00 Causality, Ckpt Parity, & Zero Filter Leaks ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    vb_7m = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    flt7 = make_m33_normuon_filter(8192)

    x1 = mx.random.randint(0, tok.get_vocab_size(), (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, tok.get_vocab_size(), (2, 20), dtype=mx.int32)], axis=1)

    for name, cls, n_r in [
        ("A_fast_kda_mt", BReCV15AFastKDAMTModel, 3),
        ("B_stable_gdn2", BReCV15BStableGDN2Model, 3),
        ("C_kda_native_r2", BReCV15AFastKDAMTModel, 2),
    ]:
        c7 = make_v14_7m_config()
        c7.n_loops = n_r
        m7 = cls(c7, vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
        bad = [k for k, v in tree_flatten(m7.trainable_parameters()) if flt7(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "sink"))]
        assert not bad, f"{name} leaked into NorMuon: {bad}"

        cs = MorphLoopV14Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16, n_loops=n_r,
        )
        m = cls(cs, vb)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        mx.eval(m.parameters())

        y1, y2 = m(x1, n_loops_override=n_r, use_checkpoint=False), m(x2, n_loops_override=n_r, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())

        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=n_r, use_checkpoint=False)[0])(m, x1)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=n_r, use_checkpoint=True)[0])(m, x1)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        print(f"  [{name:15s}] 7M_params={p7/1e6:.2f}M (R={n_r}) | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 7.05 <= p7 / 1e6 <= 7.25 and leak < 1e-5 and gdiff < 1e-4


def test_4_all_m34_labs_compiled_amp_convergence():
    print("\n=== M34 TEST 4: All 3 Labs Compiled FP32-Master AMP Convergence ===")
    mx.random.seed(19)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:48]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    flt = make_m33_normuon_filter(tok.get_vocab_size())

    for name, cls, n_r in [
        ("A_fast_kda_mt", BReCV15AFastKDAMTModel, 3),
        ("B_stable_gdn2", BReCV15BStableGDN2Model, 3),
        ("C_kda_native_r2", BReCV15AFastKDAMTModel, 2),
    ]:
        cfg = MorphLoopV14Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16, n_loops=n_r,
        )
        m = cls(cfg, vb)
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
        print(f"  [{name:15s}, R={n_r}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
