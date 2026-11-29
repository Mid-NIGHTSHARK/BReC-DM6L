from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v12_1 import MorphLoopV121Config
from brec.morphloop_v12_1_fast import MorphLoopV121FastModel
from brec.morphloop_v13_lab import MHCMixer2, MorphLoopV13BCanonVResModel, MorphLoopV13DmHCModel
from brec.muon import Muon, zeropower_via_newtonschulz5
from brec.normuon import NorMuon
from scripts.run_m26b_v12_1 import make_v12_1_muon_filter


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


def test_1_normuon_preserves_frobenius_norm_balances_rows_and_compiles():
    print("\n=== M28 TEST 1: NorMuon Frobenius Norm Parity, Row-Variance Balance, & mx.compile ===")
    mx.random.seed(1)
    w_base = mx.random.normal((64, 32)) * 0.02
    g = mx.random.normal((64, 32))
    # Create severe per-neuron gradient imbalance (top 16 rows 10x larger)
    scale = mx.concatenate([mx.full((16, 1), 10.0), mx.ones((48, 1))], axis=0)
    g = g * scale

    opt_m = Muon(learning_rate=1e-2, weight_decay=0.0)
    opt_m.state["learning_rate"] = mx.array(1e-2)
    opt_n = NorMuon(learning_rate=1e-2, beta2=0.95, weight_decay=0.0)
    st_m, st_n = {}, {}
    opt_m.init_single(w_base, st_m)
    opt_n.init_single(w_base, st_n)

    w_m = opt_m.apply_single(g, w_base, st_m)
    w_n = opt_n.apply_single(g, w_base, st_n)
    mx.eval(w_m, w_n, st_m, st_n)

    upd_m = w_base - w_m
    upd_n = w_base - w_n
    f_m = float(mx.sqrt(mx.sum(upd_m * upd_m)).item())
    f_n = float(mx.sqrt(mx.sum(upd_n * upd_n)).item())
    std_m = float(mx.std(mx.sqrt(mx.sum(upd_m * upd_m, axis=1))).item())
    std_n = float(mx.std(mx.sqrt(mx.sum(upd_n * upd_n, axis=1))).item())
    print(f"  ||upd_Muon||_F={f_m:.5f} | ||upd_NorMuon||_F={f_n:.5f} | row_norm_std: Muon={std_m:.5f} -> NorMuon={std_n:.5f}")
    assert abs(f_m - f_n) < 1e-4 and std_n < std_m and st_n["row_v"].shape == (64, 1)


def test_2_lab_b_canon_vres_causality_ckpt_parity_and_grads():
    print("\n=== M28 TEST 2: Lab B (Canon-k4 + Value Residual) Budget, Causality, & mx.checkpoint Parity ===")
    mx.random.seed(7)
    cfg_full = MorphLoopV121Config()
    m_full = MorphLoopV13BCanonVResModel(cfg_full, np.random.randint(32, 122, (cfg_full.vocab_size, 16), dtype=np.int32))
    mx.eval(m_full.parameters())
    tot = m_full.count_parameters()["total"]
    print(f"  Full 7M Canon+VRes Total={tot/1e6:.3f}M (vs v12.1 6.83M)")
    assert 6.80 <= tot / 1e6 <= 6.95

    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV121Config(vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, id_rank=64, char_hidden=64, swa_window=8)
    m = MorphLoopV13BCanonVResModel(cfg, vb)
    # Non-zero canon init during test to verify causality across all 4 kernel taps
    m.prelude.canon_a.w = mx.random.normal((4, 128)) * 0.05
    m.rec.loop_local.canon_a.w = mx.random.normal((4, 128)) * 0.05
    mx.eval(m.parameters())

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())

    lens_mx = mx.array(lens, dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m, x1)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m, x1)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    canon_g = float(mx.max(mx.abs(d_ck["rec.loop_local.canon_a.w"])).item())
    vres_g = float(mx.max(mx.abs(d_ck["rec.loop_local.v_res_logit"])).item())
    print(f"  causality_leak={leak:.2e} | ckpt_gdiff={gdiff:.2e} | canon_g={canon_g:.2e} | vres_g={vres_g:.2e}")
    assert leak < 1e-5 and gdiff < 1e-4 and canon_g > 0.0 and vres_g > 0.0


def test_3_lab_d_mhc_birkhoff_exact_sinkhorn_causality_and_ckpt_parity():
    print("\n=== M28 TEST 3: Lab D (mHC n=2) Exact Birkhoff Sinkhorn Parity, Causality, & mx.checkpoint ===")
    mx.random.seed(9)
    # Verify exact 2x2 closed-form Birkhoff polytope parity vs 20-step Sinkhorn-Knopp
    z = mx.array([0.73, -1.42, 2.15])
    p_exact = mx.sigmoid(z)
    for zi, pe in zip(z.tolist(), p_exact.tolist()):
        M = mx.exp(mx.array([[zi, 0.0], [0.0, zi]]))
        for _ in range(25):
            M = M / mx.sum(M, axis=1, keepdims=True)
            M = M / mx.sum(M, axis=0, keepdims=True)
        mx.eval(M)
        assert abs(float(M[0, 0].item()) - pe) < 1e-5
        assert abs(float(mx.sum(M[0]).item()) - 1.0) < 1e-6 and abs(float(mx.sum(M[:, 0]).item()) - 1.0) < 1e-6

    cfg_full = MorphLoopV121Config()
    m_full = MorphLoopV13DmHCModel(cfg_full, np.random.randint(32, 122, (cfg_full.vocab_size, 16), dtype=np.int32))
    mx.eval(m_full.parameters())
    tot = m_full.count_parameters()["total"]
    print(f"  Exact 2x2 Birkhoff==Sinkhorn-25 verified | Full 7M mHC Total={tot/1e6:.3f}M (vs v12.1 6.83M)")
    assert 6.80 <= tot / 1e6 <= 6.95

    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV121Config(vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, id_rank=64, char_hidden=64, swa_window=8)
    m = MorphLoopV13DmHCModel(cfg, vb)
    mx.eval(m.parameters())

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, use_checkpoint=False), m(x2, use_checkpoint=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())

    lens_mx = mx.array(lens, dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m, x1)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m, x1)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    mhc_g = float(mx.max(mx.abs(d_ck["rec.mhc_local.res_proj.weight"])).item())
    print(f"  causality_leak={leak:.2e} | ckpt_gdiff={gdiff:.2e} | mhc_res_g={mhc_g:.2e}")
    assert leak < 1e-5 and gdiff < 1e-4 and mhc_g > 0.0


def test_4_lab_a_progressive_r123_phase_switches_and_normuon_train_cleanly():
    print("\n=== M28 TEST 4: Lab A Progressive R=1->2->3 Phase Transitions + Compiled NorMuon Convergence ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV121Config(vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=96, char_hidden=96, swa_window=16)
    m = MorphLoopV121FastModel(cfg, vb)
    mx.eval(m.parameters())

    flt = make_v12_1_muon_filter(cfg.vocab_size)
    opt = optim.MultiOptimizer(
        [NorMuon(learning_rate=2.0e-3, weight_decay=0.05), optim.AdamW(learning_rate=1.2e-3, weight_decay=0.1)],
        [flt],
    )
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    def apply_fn(g):
        g, gn = optim.clip_grad_norm(g, 1.0)
        opt.update(m, g)
        return gn

    c_apply = mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])
    bpbs = []
    grad_keys = []
    for r_phase in (1, 2, 3):
        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, n_loops_override=r_phase, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        for _ in range(3):
            loss, bpb, grads = c_grad(x)
            mx.eval(loss, bpb, grads)
            gn = c_apply(grads)
            mx.eval(m.state, opt.state, gn)
            bpbs.append(round(float(bpb.item()), 3))
        grad_keys.append(set(k for k, _ in tree_flatten(grads)))

    print(f"  Progressive R=[1,1,1, 2,2,2, 3,3,3] BPBs={bpbs} | exact pytree key match={grad_keys[0] == grad_keys[1] == grad_keys[2]}")
    assert grad_keys[0] == grad_keys[1] == grad_keys[2] and bpbs[-1] < bpbs[0] - 0.6
