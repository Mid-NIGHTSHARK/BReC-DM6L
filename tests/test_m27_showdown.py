from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v12_1 import MorphLoopV121Config, MorphLoopV121Model, StaticV121Engine
from brec.morphloop_v12_1_fast import MorphLoopV121FastModel
from brec.pareto_m12 import DenseB0MuonRef
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m25b_b0_muon_fix import build_fixed_b0_trainer, make_b0_muon_filter
from scripts.run_m26b_v12_1 import build_v12_1_trainer
from scripts.run_m27_showdown import make_b0_7m_config


def _build_toy_tok():
    corpus = (
        "def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n    return compute_effective_embeddings(n-1)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_hoisted_v12_1_fast_exact_logit_and_grad_parity_vs_original():
    print("\n=== M27 TEST 1: Hoisted MorphLoopV121FastModel Exact Logit & mx.checkpoint Grad Parity vs V12.1 ===")
    mx.random.seed(7)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV121Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    m_ref = MorphLoopV121Model(cfg, vb)
    m_ref.rec.loop_global.sink_v = mx.random.normal(m_ref.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m_ref.parameters())

    m_fast = MorphLoopV121FastModel(cfg, vb)
    m_fast.update(m_ref.parameters())
    mx.eval(m_fast.parameters())

    xs = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    y_ref = m_ref(xs, use_checkpoint=False)
    y_fast = m_fast(xs, use_checkpoint=False)
    mx.eval(y_ref, y_fast)
    ldiff = float(mx.max(mx.abs(y_ref - y_fast)).item())

    l_ref, g_ref = nn.value_and_grad(m_ref, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m_ref, xs)
    l_ck, g_ck = nn.value_and_grad(m_fast, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m_fast, xs)
    mx.eval(l_ref, g_ref, l_ck, g_ck)
    d_ref, d_ck = dict(tree_flatten(g_ref)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_ref[k] - d_ck[k])).item()) for k in d_ref)
    sk_g = float(mx.max(mx.abs(d_ck["rec.loop_global.sink_k"])).item())
    sv_g = float(mx.max(mx.abs(d_ck["rec.loop_global.sink_v"])).item())
    ss_g = float(mx.max(mx.abs(d_ck["rec.loop_global.ssmax_s"])).item())
    print(f"  logit_diff={ldiff:.2e} | ckpt_grad_diff={gdiff:.2e} | sink_k_g={sk_g:.2e} | sink_v_g={sv_g:.2e} | ssmax_g={ss_g:.2e}")
    assert ldiff < 1e-5 and gdiff < 1e-4 and sk_g > 0.0 and sv_g > 0.0 and ss_g > 0.0


def test_2_b0_7m_iso_param_budget_and_zero_emb_leak():
    print("\n=== M27 TEST 2: B0-Muon-7M Exact Iso-Param Match (~6.83M) & Zero Embedding Leak into Muon ===")
    cfg = make_b0_7m_config(vocab_size=8192, seq_len=128)
    m = DenseB0MuonRef(cfg)
    mx.eval(m.parameters())
    flt = make_b0_muon_filter(8192)
    flat = tree_flatten(m.trainable_parameters())
    tot = sum(v.size for _, v in flat)
    muon_p = sum(v.size for k, v in flat if flt(k, v))
    adam_p = tot - muon_p
    bad = [k for k, v in flat if flt(k, v) and (max(v.shape) >= 8192 or "emb" in k.lower())]
    print(f"  B0-Muon-7M Total={tot/1e6:.2f}M (Muon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M) | cfg={cfg}")
    assert 6.65 <= tot / 1e6 <= 7.05 and not bad and muon_p > 4_000_000


def test_3_static_engine_parity_on_fast_model():
    print("\n=== M27 TEST 3: StaticV121Engine Exact Parity (<1e-5) on MorphLoopV121FastModel (R=2 & R=3) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV121Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8,
    )
    m = MorphLoopV121FastModel(cfg, vb)
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m.parameters())
    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for r_m in (2, 3):
        full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
        eng = StaticV121Engine(m, global_cap=32)
        l_pre, st = eng.prefill(x[:, :10], n_loops=r_m)
        parts = [l_pre[0]]
        for t in range(10, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), st)[None, :])
        inc_l = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_l, inc_l)
        err = float(mx.max(mx.abs(full_l - inc_l)).item())
        print(f"  [Fused R={r_m}, W=8, L=24] max_logit_diff = {err:.2e}")
        assert err < 1e-5


def test_4_both_m27_models_converge_sharply_on_real_mc8k_shard():
    print("\n=== M27 TEST 4: Both B0-Muon-7M & Hoisted BReC-v12.1-7M Converge Sharply on Real mc8k_v3 ===")
    data_dir = Path("data/mix_250mb")
    tok, tr, _, _, _, _, _ = load_mc8k_data(data_dir)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq = np.asarray(tr[:64], dtype=np.int32)
    x = mx.array(np.repeat(seq[None, :], 2, axis=0), dtype=mx.int32)

    # 1. B0-Muon-7M
    mx.random.seed(42)
    m_b0 = DenseB0MuonRef(make_b0_7m_config(vocab_size=tok.get_vocab_size(), seq_len=128))
    mx.eval(m_b0.parameters())
    opt_b0, cg_b0, ca_b0, _ = build_fixed_b0_trainer(m_b0, tok.get_vocab_size(), lens_mx, 2.0e-3, 1.2e-3, 12, 3)
    bp_b0 = []
    for _ in range(8):
        l0, b0, g0 = cg_b0(x); mx.eval(l0, b0, g0)
        l1, b1, g1 = cg_b0(x); mx.eval(l1, b1, g1)
        gn, lr_v = ca_b0(g0, g1); mx.eval(m_b0.state, opt_b0.state, gn, lr_v)
        bp_b0.append(round(float(b0.item()), 3))

    # 2. Hoisted BReC-v12.1-7M
    mx.random.seed(42)
    m_v12 = MorphLoopV121FastModel(MorphLoopV121Config(seq_len=64), vb_np)
    mx.eval(m_v12.parameters())
    opt_v12, cg_v12, ca_v12, _ = build_v12_1_trainer(m_v12, lens_mx, 2.0e-3, 1.2e-3, 12, 3)
    bp_v12 = []
    for _ in range(8):
        l0, b0, g0 = cg_v12(x); mx.eval(l0, b0, g0)
        l1, b1, g1 = cg_v12(x); mx.eval(l1, b1, g1)
        gn, lr_v = ca_v12(g0, g1); mx.eval(m_v12.state, opt_v12.state, gn, lr_v)
        bp_v12.append(round(float(b0.item()), 3))

    print(f"  [B0-Muon-7M   ] BPBs={bp_b0}")
    print(f"  [BReC-v12.1-7M] BPBs={bp_v12}")
    assert bp_b0[-1] < bp_b0[0] - 0.8 and bp_v12[-1] < bp_v12[0] - 0.8
