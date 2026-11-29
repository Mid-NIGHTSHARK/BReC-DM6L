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
from brec.morphloop_v15_r3_lab import (
    BReCV15AHeteroKDAModel,
    BReCV15BHeteroStableGDN2Model,
    BReCV15CConformalPARCAEModel,
    HeteroFastKDAFG2Branch,
    HeteroStableGDN2Branch,
    RecurrentCoreConformalPARCAE,
)
from brec.normuon import NorMuon
from scripts.run_m35_v15_r3_lab import make_m35_normuon_filter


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


def test_1_hetero_branches_adversarial_neg35_forward_and_backward_parity():
    print("\n=== M35 TEST 1: Hetero KDA & Hetero Stable GDN-2 Exact Parity (<1e-4) Under Saturated log_a=-3.5 (Fwd + Bwd!) ===")
    mx.random.seed(5)
    for name, cls in [("HeteroKDA", HeteroFastKDAFG2Branch), ("HeteroStableGDN2", HeteroStableGDN2Branch)]:
        br = cls(d_model=64, n_heads=4, d_head=16, chunk_size=16)
        # Adversarial stress-test: saturate KDA heads near log_a = -3.5 while iso heads stay near 0!
        br.fg2_gate_alpha_cw.bias = mx.full((32,), 10.0)
        br.fg2_gate_alpha_iso.bias = mx.array([2.5, 4.0], dtype=mx.float32)
        br.o_proj.weight = mx.random.normal(br.o_proj.weight.shape) * 0.05
        mx.eval(br.parameters())

        x = mx.random.normal((2, 39, 64))
        y_c = br(x)
        y_r = br.forward_recurrent_ref(x)
        mx.eval(y_c, y_r)
        fwd_diff = float(mx.max(mx.abs(y_c - y_r)).item())

        # Also verify exact backward gradient parity & zero NaNs when upper triangle hits exp(+56)!
        gx_c = mx.grad(lambda inp: mx.mean(br(inp) ** 2))(x)
        gx_r = mx.grad(lambda inp: mx.mean(br.forward_recurrent_ref(inp) ** 2))(x)
        mx.eval(gx_c, gx_r)
        assert mx.all(mx.isfinite(gx_c)).item(), f"{name} produced non-finite grads at log_a=-3.5!"
        bwd_diff = float(mx.max(mx.abs(gx_c - gx_r)).item())
        print(f"  [{name:16s}, saturated log_a=-3.5, L=39] fwd_diff={fwd_diff:.2e} | bwd_grad_diff={bwd_diff:.2e}")
        assert fwd_diff < 1e-4 and bwd_diff < 1e-4


def test_2_conformal_parcae_exact_angle_preservation_and_norm_scaling():
    print("\n=== M35 TEST 2: Blockwise Conformal PARCAE Exact Angle Preservation (A_g^T A_g == gamma_g^2 I) ===")
    mx.random.seed(11)
    cfg = MorphLoopV14Config(vocab_size=512, d_model=64, n_heads=4, n_kv_heads=2, d_ffn=128, id_rank=32, char_hidden=32, swa_window=8)
    core = RecurrentCoreConformalPARCAE(cfg, n_groups=4)
    core.conformal_omega = mx.random.normal((32,)) * 1.2
    mx.eval(core.parameters())

    # Zero h0 isolates pure A_bar * h conformal transition
    h0 = mx.zeros((1, 4, 64))
    u = mx.random.normal((1, 4, 64))
    v = mx.random.normal((1, 4, 64))
    au = core.contractive_mix(u, h0)
    av = core.contractive_mix(v, h0)
    mx.eval(au, av)

    # Inside every group g, cosine similarity between (u_g, v_g) MUST be 100% preserved!
    gammas = mx.sigmoid(core.conformal_decay_logit)
    mx.eval(gammas)
    max_cos_err = 0.0
    max_norm_err = 0.0
    dg = 64 // 4
    for g in range(4):
        ug, vg = u[..., g * dg : (g + 1) * dg], v[..., g * dg : (g + 1) * dg]
        aug, avg = au[..., g * dg : (g + 1) * dg], av[..., g * dg : (g + 1) * dg]
        cos_in = mx.sum(ug * vg, axis=-1) / (mx.sqrt(mx.sum(ug * ug, axis=-1)) * mx.sqrt(mx.sum(vg * vg, axis=-1)) + 1e-8)
        cos_out = mx.sum(aug * avg, axis=-1) / (mx.sqrt(mx.sum(aug * aug, axis=-1)) * mx.sqrt(mx.sum(avg * avg, axis=-1)) + 1e-8)
        norm_ratio = mx.sqrt(mx.sum(aug * aug, axis=-1)) / (mx.sqrt(mx.sum(ug * ug, axis=-1)) + 1e-8)
        mx.eval(cos_in, cos_out, norm_ratio)
        max_cos_err = max(max_cos_err, float(mx.max(mx.abs(cos_in - cos_out)).item()))
        max_norm_err = max(max_norm_err, float(mx.max(mx.abs(norm_ratio - float(gammas[g].item()))).item()))
    print(f"  max_intra_group_cosine_err={max_cos_err:.2e} | max_group_norm_scale_err={max_norm_err:.2e}")
    assert max_cos_err < 1e-5 and max_norm_err < 1e-5


def test_3_all_m35_labs_budgets_zero_dim_causality_ckpt_and_zero_normuon_leak():
    print("\n=== M35 TEST 3: All 3 Labs — Budgets, 0-Dim Guard, 0.00e+00 Causality, Ckpt Parity, & Zero Filter Leaks ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    vb_7m = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    flt7 = make_m35_normuon_filter(8192)

    x1 = mx.random.randint(0, tok.get_vocab_size(), (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, tok.get_vocab_size(), (2, 20), dtype=mx.int32)], axis=1)

    for name, cls in [
        ("A_hetero_kda", BReCV15AHeteroKDAModel),
        ("B_hetero_sgdn2", BReCV15BHeteroStableGDN2Model),
        ("C_conformal_parcae", BReCV15CConformalPARCAEModel),
    ]:
        m7 = cls(make_v14_7m_config(), vb_7m)
        assert_no_zero_dim_params(m7)
        p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
        bad = [k for k, v in tree_flatten(m7.trainable_parameters()) if flt7(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "conformal_", "sink"))]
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
        print(f"  [{name:18s}] 7M_params={p7/1e6:.2f}M | leak={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert 7.00 <= p7 / 1e6 <= 7.20 and leak < 1e-5 and gdiff < 1e-4


def test_4_all_m35_labs_compiled_amp_convergence():
    print("\n=== M35 TEST 4: All 3 Labs Compiled FP32-Master AMP Convergence ===")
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
    flt = make_m35_normuon_filter(cfg.vocab_size)

    for name, cls in [
        ("A_hetero_kda", BReCV15AHeteroKDAModel),
        ("B_hetero_sgdn2", BReCV15BHeteroStableGDN2Model),
        ("C_conformal_parcae", BReCV15CConformalPARCAEModel),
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
        print(f"  [{name:18s}] 5-step compiled AMP BPBs={bpbs}")
        assert bpbs[-1] < bpbs[0] - 0.3
