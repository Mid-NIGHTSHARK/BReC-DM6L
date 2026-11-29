from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v11_final import (
    MorphLoopV11FinalConfig,
    MorphLoopV11FinalModel,
    MorphLoopMoRV2Model,
    StaticV11FinalEngine,
    make_v11_final_18m_config,
)
from brec.morphloop_v11b_mor import MorphLoopMoRConfig
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m25_overnight import (
    _b0_loss,
    eval_passkey_retrieval,
    load_b0_bpe_data,
    load_mc8k_data,
)


def _build_toy_tok():
    corpus = (
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_v11_final_7m_18m_budgets_causality_and_ckpt_parity():
    print("\n=== M25 TEST 1: BReC-v11-Final 7M & 18M Budgets, Causality, & mx.checkpoint+Anytime Parity ===")
    mx.random.seed(7)
    vb7 = np.random.randint(32, 122, size=(8192, 12), dtype=np.int32)
    m7 = MorphLoopV11FinalModel(MorphLoopV11FinalConfig(), vb7)
    m18 = MorphLoopV11FinalModel(make_v11_final_18m_config(), vb7)
    m18.set_dtype(mx.bfloat16)
    mx.eval(m7.parameters(), m18.parameters())
    p7, p18 = m7.count_parameters()["total"] / 1e6, m18.count_parameters()["total"] / 1e6
    print(f"  7M={p7:.2f}M | 18M={p18:.2f}M (BF16)")
    assert 6.6 <= p7 <= 7.0 and 17.5 <= p18 <= 19.2

    # Causality + exact checkpoint gradient parity with include_anytime=True
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11FinalConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    ms = MorphLoopV11FinalModel(cfg, vb)
    mx.eval(ms.parameters())
    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = ms(x1, use_checkpoint=False), ms(x2, use_checkpoint=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    assert leak < 1e-5

    lens_mx = mx.array(lens, dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(ms, lambda m, inp: m.compute_loss(inp, lens_mx, include_anytime=True, use_checkpoint=False)[0])(ms, x1)
    l_ck, g_ck = nn.value_and_grad(ms, lambda m, inp: m.compute_loss(inp, lens_mx, include_anytime=True, use_checkpoint=True)[0])(ms, x1)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    print(f"  causality_leak={leak:.2e} | ckpt+anytime max_grad_diff={gdiff:.2e}")
    assert gdiff < 1e-4


def test_2_static_v11_final_engine_r2_and_r3_exact_parity():
    print("\n=== M25 TEST 2: StaticV11FinalEngine Exact Parity for BOTH Fused R=2 & Fused R=3 (L=24 > W=8) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11FinalConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8,
    )
    m = MorphLoopV11FinalModel(cfg, vb)
    mx.eval(m.parameters())
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for r_mode in (2, 3):
        full_l = m(x, e_eff=e_eff, n_loops_override=r_mode, use_checkpoint=False)
        eng = StaticV11FinalEngine(m, global_cap=32)
        l_pre, st = eng.prefill(x[:, :10], n_loops=r_mode)
        parts = [l_pre[0]]
        for t in range(10, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), st)[None, :])
        inc_l = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_l, inc_l)
        err = float(mx.max(mx.abs(full_l - inc_l)).item())
        print(f"  [Fused R={r_mode}, W=8, L=24] max_logit_diff={err:.2e}")
        assert err < 1e-5


def test_3_bounded_tanh_mor_v2_uncollapsible_causality_and_grads():
    print("\n=== M25 TEST 3: Bounded-Tanh MoR-v2 Strict Causality, Grads, & Uncollapsible Recovery ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, budget_loss_w=0.0,
    )
    m = MorphLoopMoRV2Model(cfg, vb)
    mx.eval(m.parameters())
    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1, use_checkpoint=False, full_capacity=False), m(x2, use_checkpoint=False, full_capacity=False)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())

    lens_mx = mx.array(lens, dtype=mx.int32)
    b0 = mx.array([0.0], dtype=mx.float32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, b1=b0, b2=b0, use_checkpoint=False)[0])(m, x1)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, b1=b0, b2=b0, use_checkpoint=True)[0])(m, x1)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    r1_g = float(mx.max(mx.abs(d_ck["router1.weight"])).item())

    # Prove uncollapsibility: even with massive -100x router weights, b1=+1.05 forces 100% routed!
    m.router1.weight = m.router1.weight * 500.0
    mx.eval(m.router1.weight)
    _, _, _, f2_hi, _ = m.compute_loss(x1, lens_mx, b1=mx.array([1.05]), b2=mx.array([1.05]), include_mtp=False, full_capacity=True)
    mx.eval(f2_hi)
    print(f"  causality_leak={leak:.2e} | ckpt_gdiff={gdiff:.2e} | r1_g={r1_g:.3e} | forced_b1=+1.05 -> R2={float(f2_hi.item())*100:.1f}%")
    assert leak < 1e-5 and gdiff < 1e-4 and r1_g > 0.0 and float(f2_hi.item()) > 0.99


def test_4_offline_data_loaders_and_b0_smoke():
    print("\n=== M25 TEST 4: Offline Data Loaders (16k BPE + mc8k_v3) & B0-Muon Smoke Check ===")
    data_dir = Path("data/mix_250mb")
    assert data_dir.exists(), "data/mix_250mb not found!"
    tok_b0, tr_b0, ve_b0, vc_b0, bpt_b0, lens_b0 = load_b0_bpe_data(data_dir)
    tok_mc, tr_mc, ve_mc, vc_mc, bpt_mc, _, _ = load_mc8k_data(data_dir)
    print(f"  B0 16k BPE: V={tok_b0.get_vocab_size()} bpt={bpt_b0:.3f} train_toks={len(tr_b0):,}")
    print(f"  mc8k_v3   : V={tok_mc.get_vocab_size()} bpt={bpt_mc:.3f} train_toks={len(tr_mc):,}")

    b0 = DenseB0MuonRef(DenseB0RefConfig(vocab_size=tok_b0.get_vocab_size(), seq_len=128))
    mx.eval(b0.parameters())
    x = mx.array(tr_b0[:32][None, :], dtype=mx.int32)
    loss, bpb, _ = _b0_loss(b0, x, mx.array(lens_b0, dtype=mx.int32))
    mx.eval(loss, bpb)
    print(f"  B0 forward/loss smoke bpb={float(bpb.item()):.3f}")
    assert float(bpb.item()) > 0.5


def test_5_passkey_retrieval_harness_smoke():
    print("\n=== M25 TEST 5: Long-Context Passkey Retrieval Probe Smoke Check ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV11FinalConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=16,
    )
    m = MorphLoopV11FinalModel(cfg, vb)
    mx.eval(m.parameters())
    pk = eval_passkey_retrieval(m, tok, mx.array(lens, dtype=mx.int32), contexts_bytes=(512, 1024), n_trials=2)
    print(f"  Passkey smoke: {pk}")
    assert "1K" in pk and pk["1K"]["ans_bpb"] > 0.0
