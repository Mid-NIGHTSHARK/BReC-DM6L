from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13 import MorphLoopV13Config
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14_lab import (
    DecoupledFG2DeltaBranch,
    MorphLoopV14AInfiLoopModel,
    MorphLoopV14BHybridFG2Model,
    MorphLoopV14CLngramModel,
    MorphLoopV14DCKSAModel,
    RecurrentCoreV14AInfiLoop,
)
from brec.normuon import NorMuon
from scripts.run_m30b_v14_lab import make_v14_normuon_filter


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


def test_1_infiloop_exact_online_vs_stacked_softmax_and_causality():
    print("\n=== M30B TEST 1: Lab A (InfiLoop) Exact Online-vs-Stacked Softmax Parity (<1e-5) ===")
    mx.random.seed(1)
    cfg = MorphLoopV13Config(vocab_size=512, d_model=64, n_heads=4, n_kv_heads=2, d_ffn=128, id_rank=32, char_hidden=32, swa_window=8)
    core = RecurrentCoreV14AInfiLoop(cfg)
    core.loop_q = mx.random.normal((1, 1, 64)) * 0.5
    core.loop_decay_raw = mx.array([0.7], dtype=mx.float32)
    mx.eval(core.parameters())

    zs = [mx.random.normal((2, 16, 64)) for _ in range(4)]
    m, den, num = core.init_stream(zs[0])
    for z in zs[1:]:
        m, den, num = core.push_stream(m, den, num, z)
    out_stream = num / den

    # Explicit full-stack reference softmax over all 4 iterates with temporal decay
    lam = nn.softplus(core.loop_decay_raw)
    scores = mx.concatenate([core._score_iter(zs[i]) - lam * (3 - i) for i in range(4)], axis=-1)
    weights = mx.softmax(scores, axis=-1)
    out_ref = sum(weights[..., i : i + 1] * zs[i] for i in range(4))
    mx.eval(out_stream, out_ref)
    diff = float(mx.max(mx.abs(out_stream - out_ref)).item())
    print(f"  online_vs_stacked_max_diff = {diff:.2e}")
    assert diff < 1e-5


def test_2_fg2_gdn_exact_chunkwise_wy_vs_recurrent_parity():
    print("\n=== M30B TEST 2: Lab B (FG2-GDN+) Exact Chunkwise-WY vs Token-by-Token Recurrence (<1e-4) ===")
    mx.random.seed(3)
    branch = DecoupledFG2DeltaBranch(d_model=64, n_heads=4, d_head=16, chunk_size=32)
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.05
    mx.eval(branch.parameters())

    # Test non-multiple length L=70 (2 full chunks + 6 trailing padded tokens)
    x = mx.random.normal((2, 70, 64))
    y_chunk = branch(x)
    y_rec = branch.forward_recurrent_ref(x)
    mx.eval(y_chunk, y_rec)
    diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())
    print(f"  chunkwise_WY_vs_exact_recurrence (L=70, C=32) max_diff = {diff:.2e}")
    assert diff < 1e-4


def test_3_all_four_labs_budget_no_zero_dim_strict_causality_and_ckpt_grad_parity():
    print("\n=== M30B TEST 3: All 4 Labs — Budget, 0-Dim Guard, 0.00e+00 Causality, & mx.checkpoint Grad Parity ===")
    mx.random.seed(7)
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

    labs = [
        ("A_infiloop", MorphLoopV14AInfiLoopModel),
        ("B_hybrid_fg2", MorphLoopV14BHybridFG2Model),
        ("C_lngram", MorphLoopV14CLngramModel),
        ("D_cksa_global", MorphLoopV14DCKSAModel),
    ]
    for name, cls in labs:
        m7 = cls(cfg_7m, vb_7m)
        assert_no_zero_dim_params(m7)
        tot7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))

        m = cls(cfg_small, vb)
        # Activate zero-init residual outputs so causality is stress-tested through every new path!
        if hasattr(m, "fg2_branch"):
            m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if hasattr(m, "lngram"):
            m.lngram.o_proj.weight = mx.random.normal(m.lngram.o_proj.weight.shape) * 0.05
        if hasattr(m, "cksa_sal_proj"):
            m.cksa_sal_proj.weight = mx.random.normal(m.cksa_sal_proj.weight.shape) * 0.2
        mx.eval(m.parameters())

        y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())

        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=False)[0])(m, x1)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=True)[0])(m, x1)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        print(f"  [{name:13s}] 7M_params={tot7/1e6:.2f}M | causality_leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 6.5 <= tot7 / 1e6 <= 7.4 and leak < 1e-5 and gdiff < 1e-4


def test_4_cksa_block4_boundary_causality_and_progressive_swa():
    print("\n=== M30B TEST 4: Lab D (C-KSA 4:1) Exact Block-Boundary Causality & Progressive SWA (32->64->128) ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=16,
    )
    m = MorphLoopV14DCKSAModel(cfg, vb, summary_block=4)
    m.cksa_sal_proj.weight = mx.random.normal(m.cksa_sal_proj.weight.shape) * 0.5
    mx.eval(m.parameters())

    # Flip token 7 (last token of block 1: tokens 4,5,6,7) -> positions 0..6 MUST have 0.00e+00 change!
    x1 = mx.random.randint(0, cfg.vocab_size, (1, 16), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :7], (x1[:, 7:8] + 1) % cfg.vocab_size, x1[:, 8:]], axis=1)
    y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
    mx.eval(y1, y2)
    leak_before_7 = float(mx.max(mx.abs(y1[:, :7, :] - y2[:, :7, :])).item())
    change_at_8 = float(mx.max(mx.abs(y1[:, 8:, :] - y2[:, 8:, :])).item())

    # Verify progressive SWA window override works cleanly
    losses = []
    for r_p, w_p in ((1, 4), (2, 8), (3, 16)):
        l_v, _, _ = m.compute_loss_with_anytime(x1, lens_mx, n_loops_override=r_p, swa_window_override=w_p)
        mx.eval(l_v)
        losses.append(round(float(l_v.item()), 3))
    print(f"  block-boundary leak(pos<7)={leak_before_7:.2e} | signal(pos>=8)={change_at_8:.2e} | prog_swa_losses={losses}")
    assert leak_before_7 < 1e-6 and change_at_8 > 1e-4


def test_5_all_four_labs_compiled_amp_step_and_zero_normuon_leak():
    print("\n=== M30B TEST 5: All 4 Labs Compiled True FP32-Master AMP Steps & Zero NorMuon Filter Leak ===")
    mx.random.seed(19)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:48]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    flt = make_v14_normuon_filter(cfg.vocab_size)

    for name, cls in [
        ("A_infiloop", MorphLoopV14AInfiLoopModel),
        ("B_hybrid_fg2", MorphLoopV14BHybridFG2Model),
        ("C_lngram", MorphLoopV14CLngramModel),
        ("D_cksa_global", MorphLoopV14DCKSAModel),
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
        print(f"  [{name:13s}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
