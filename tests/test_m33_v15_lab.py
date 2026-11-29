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
from brec.morphloop_v15_lab import (
    BReCV15AKDAModel,
    BReCV15BRLTModel,
    BReCV15CFastHopModel,
    StableKDAFG2Branch,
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


def test_1_kda_fg2_exact_chunkwise_wy_vs_token_recurrence_parity():
    print("\n=== M33 TEST 1: Stable KDA-FG2 Exact Chunkwise-WY (C=16) vs Token Recurrence (<1e-4) ===")
    mx.random.seed(5)
    branch = StableKDAFG2Branch(d_model=64, n_heads=4, d_head=16, chunk_size=16)
    # Randomize channel-wise decay scales & biases so every channel has a distinct timescale!
    branch.fg2_alpha_scale = mx.random.normal((4, 16)) * 0.8
    branch.fg2_gate_alpha.bias = mx.random.normal((64,)) * 1.5 - 1.0
    branch.fg2_gate_bv.bias = mx.random.normal((64,)) * 1.0
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.05
    mx.eval(branch.parameters())

    # Non-multiple length L=39 (2 full C=16 chunks + 7 trailing padded tokens)
    x = mx.random.normal((2, 39, 64))
    y_chunk = branch(x)
    y_rec = branch.forward_recurrent_ref(x)
    mx.eval(y_chunk, y_rec)
    diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())
    print(f"  KDA-FG2 (128 ch-decay + 128 ch-write, L=39, C=16) max_diff = {diff:.2e}")
    assert diff < 1e-4


def test_2_all_m33_labs_budgets_zero_dim_causality_and_ckpt_grad_parity():
    print("\n=== M33 TEST 2: All 3 Labs — Budgets, 0-Dim Guard, 0.00e+00 Causality, & mx.checkpoint Grad Parity ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg_small = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    vb_7m = np.random.randint(32, 122, (8192, 16), dtype=np.int32)

    x1 = mx.random.randint(0, cfg_small.vocab_size, (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, cfg_small.vocab_size, (2, 20), dtype=mx.int32)], axis=1)

    for name, cls in [
        ("A_kda_fg2", BReCV15AKDAModel),
        ("B_rlt_parcae", BReCV15BRLTModel),
        ("C_fasthop_r3", BReCV15CFastHopModel),
    ]:
        m7 = cls(make_v14_7m_config(), vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))

        m = cls(cfg_small, vb)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if hasattr(m, "rlt_time_w2"):
            m.rlt_time_w2.weight = mx.random.normal(m.rlt_time_w2.weight.shape) * 0.05
        mx.eval(m.parameters())

        y1, y2 = m(x1, n_loops_override=3, use_checkpoint=False), m(x2, n_loops_override=3, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())

        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=3, use_checkpoint=False)[0])(m, x1)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=3, use_checkpoint=True)[0])(m, x1)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        print(f"  [{name:12s}] 7M_params={p7/1e6:.2f}M | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 7.00 <= p7 / 1e6 <= 7.25 and leak < 1e-5 and gdiff < 1e-4


def test_3_m33_normuon_filter_and_rlt_depth_sweep():
    print("\n=== M33 TEST 3: Zero Filter Leak Into NorMuon & RLT Smooth R=1..4 Sweep ===")
    cfg = make_v14_7m_config()
    vb = np.random.randint(32, 122, (cfg.vocab_size, 16), dtype=np.int32)
    flt = make_m33_normuon_filter(cfg.vocab_size)
    for name, cls in [("A_kda_fg2", BReCV15AKDAModel), ("B_rlt_parcae", BReCV15BRLTModel)]:
        m = cls(cfg, vb)
        bad = [k for k, v in tree_flatten(m.trainable_parameters()) if flt(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "rlt_time", "sink"))]
        assert not bad, f"{name} leaked into NorMuon: {bad}"

    tok = _build_toy_tok()
    vb_s, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg_s = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    m_rlt = BReCV15BRLTModel(cfg_s, vb_s)
    x = mx.random.randint(0, cfg_s.vocab_size, (1, 24), dtype=mx.int32)
    for r in (1, 2, 3, 4):
        out = m_rlt(x, n_loops_override=r, use_checkpoint=False)
        mx.eval(out)
        assert mx.all(mx.isfinite(out)).item()
    print("  Filter clean (0 leaks) & RLT R=1..4 finite outputs verified.")


def test_4_all_m33_labs_compiled_amp_convergence():
    print("\n=== M33 TEST 4: All 3 Labs Compiled FP32-Master AMP Convergence ===")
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
    flt = make_m33_normuon_filter(cfg.vocab_size)

    for name, cls in [
        ("A_kda_fg2", BReCV15AKDAModel),
        ("B_rlt_parcae", BReCV15BRLTModel),
        ("C_fasthop_r3", BReCV15CFastHopModel),
    ]:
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
        print(f"  [{name:12s}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
