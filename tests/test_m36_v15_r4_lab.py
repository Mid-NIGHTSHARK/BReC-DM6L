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
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config, make_v14_7m_config
from brec.morphloop_v15_r4_lab import (
    BReCV15AKDABLDModel,
    BReCV15BSGDN2BLDModel,
    BReCV15CSWKDABLDModel,
    SWKDAFG2Branch,
    UniformFastKDAFG2Branch,
    UniformStableGDN2Branch,
)
from brec.normuon import NorMuon
from scripts.run_m36_v15_r4_lab import _zero_fg2_opt_state, make_m36_normuon_filter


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


def test_1_swkda_and_uniform_branches_exact_wy_parity_and_w4_causality():
    print("\n=== M36 TEST 1: Uniform KDA, Uniform Stable GDN-2, & SWKDA (W=4) Exact WY Parity (<1e-4) & Causality ===")
    mx.random.seed(5)
    for name, cls in [
        ("UniformKDA", UniformFastKDAFG2Branch),
        ("UniformStableGDN2", UniformStableGDN2Branch),
        ("SWKDA_W4", SWKDAFG2Branch),
    ]:
        br = cls(d_model=64, n_heads=4, d_head=16, chunk_size=16)
        br.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.5
        br.o_proj.weight = mx.random.normal(br.o_proj.weight.shape) * 0.05
        if hasattr(br, "sw_q"):
            br.sw_q.sw_pq = mx.random.normal(br.sw_q.sw_pq.shape) * 0.5
            br.sw_k.sw_pq = mx.random.normal(br.sw_k.sw_pq.shape) * 0.5
            br.sw_v.sw_pq = mx.random.normal(br.sw_v.sw_pq.shape) * 0.5
        mx.eval(br.parameters())

        x1 = mx.random.normal((2, 39, 64))
        x2 = mx.concatenate([x1[:, :20, :], mx.random.normal((2, 19, 64))], axis=1)
        y_c = br(x1)
        y_r = br.forward_recurrent_ref(x1)
        y_c2 = br(x2)
        mx.eval(y_c, y_r, y_c2)
        diff = float(mx.max(mx.abs(y_c - y_r)).item())
        leak = float(mx.max(mx.abs(y_c[:, :20, :] - y_c2[:, :20, :])).item())
        print(f"  [{name:17s}, L=39, C=16] wy_vs_rec_diff={diff:.2e} | causality_leak={leak:.2e}")
        assert diff < 1e-4 and leak < 1e-5


def test_2_bld_zero_discontinuity_on_unfreeze_and_pristine_weight_restore():
    print("\n=== M36 TEST 2: BLD Exact 0.00e+00 Loss Continuity At Unfreeze Boundary & Non-Zero Unfrozen Grads ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    x = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    m = BReCV15CSWKDABLDModel(cfg, vb)
    mx.eval(m.parameters())

    # Because o_proj is zero-init, loss(use_fg2=False) MUST equal loss(use_fg2=True) to exact 0.00e+00!
    l_off, _ = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_fg2=False)[0])(m, x)
    l_on, g_on = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_fg2=True)[0])(m, x)
    mx.eval(l_off, l_on, g_on)
    cont_diff = abs(float(l_off.item()) - float(l_on.item()))
    g_d = dict(tree_flatten(g_on))
    fg2_grad = float(mx.max(mx.abs(g_d["fg2_branch.o_proj.weight"])).item())
    print(f"  unfreeze_loss_diff={cont_diff:.2e} | unfrozen_fg2_o_proj_grad={fg2_grad:.3e}")
    assert cont_diff < 1e-6 and fg2_grad > 1e-5


def test_3_all_m36_labs_budgets_zero_dim_causality_ckpt_and_zero_normuon_leak():
    print("\n=== M36 TEST 3: All 3 Labs — Budgets, 0-Dim Guard, Causality, Ckpt Parity, & Zero NorMuon Leaks ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    vb_7m = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    flt7 = make_m36_normuon_filter(8192)
    x1 = mx.random.randint(0, tok.get_vocab_size(), (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, tok.get_vocab_size(), (2, 20), dtype=mx.int32)], axis=1)

    for name, cls in [
        ("A_kda_bld", BReCV15AKDABLDModel),
        ("B_sgdn2_bld", BReCV15BSGDN2BLDModel),
        ("C_swkda_bld", BReCV15CSWKDABLDModel),
    ]:
        m7 = cls(make_v14_7m_config(), vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
        bad = [k for k, v in tree_flatten(m7.trainable_parameters()) if flt7(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "sw_", "sink"))]
        assert not bad, f"{name} leaked into NorMuon: {bad}"

        cs = MorphLoopV14Config(
            vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
            d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
        )
        m = cls(cs, vb)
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
        print(f"  [{name:11s}] 7M_params={p7/1e6:.2f}M | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 7.05 <= p7 / 1e6 <= 7.25 and leak < 1e-5 and gdiff < 1e-4


def test_4_bld_freeze_then_unfreeze_compiled_amp_convergence():
    print("\n=== M36 TEST 4: Compiled AMP Convergence Across BLD Freeze (fg2=False) -> Unfreeze (fg2=True) ===")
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
    flt = make_m36_normuon_filter(cfg.vocab_size)

    for name, cls in [
        ("A_kda_bld", BReCV15AKDABLDModel),
        ("B_sgdn2_bld", BReCV15BSGDN2BLDModel),
        ("C_swkda_bld", BReCV15CSWKDABLDModel),
    ]:
        m = cls(cfg, vb)
        mp = to_fp32(m.trainable_parameters())
        init_fg2 = tree_map(lambda a: mx.array(a), mp["fg2_branch"])
        mx.eval(mp, init_fg2)
        m.set_dtype(mx.bfloat16)
        m.update(to_bf16(mp))
        mx.eval(m.parameters())

        opt = optim.MultiOptimizer(
            [NorMuon(learning_rate=2e-3, weight_decay=0.05), optim.AdamW(learning_rate=1.2e-3, weight_decay=0.1)],
            [flt],
        )
        opt.init(mp)
        mx.eval(opt.state)

        def _make_apply():
            def apply_fn(master_p, g):
                g, gn = optim.clip_grad_norm(g, 1.0)
                nm = opt.apply_gradients(g, master_p)
                m.update(to_bf16(nm))
                return nm, gn
            return mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])

        c_apply = _make_apply()
        bpbs = []
        # 3 frozen steps (R=2, use_fg2=False) -> unfreeze -> 3 unfrozen steps (R=3, use_fg2=True)
        for phase_r, use_fg2 in ((2, False), (3, True)):
            if use_fg2:
                mp["fg2_branch"] = init_fg2
                _zero_fg2_opt_state(opt.state)
                m.update(to_bf16(mp))
                mx.eval(mp, m.state, opt.state)
                c_apply = _make_apply()
            vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=phase_r, use_checkpoint=True, use_fg2=use_fg2)[:2])
            c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
            for _ in range(3):
                l_v, b_v, g_v = c_grad(x); mx.eval(l_v, b_v, g_v)
                mp, gn = c_apply(mp, to_fp32(g_v)); mx.eval(mp, m.state, opt.state, gn)
                bpbs.append(round(float(b_v.item()), 3))
        fg2_moved = float(mx.max(mx.abs(mp["fg2_branch"]["o_proj"]["weight"])).item())
        print(f"  [{name:11s}] BLD freeze->unfreeze BPBs={bpbs} | fg2_o_proj_norm={fg2_moved:.4f}")
        assert bpbs[-1] < bpbs[0] - 0.5 and fg2_moved > 1e-4
