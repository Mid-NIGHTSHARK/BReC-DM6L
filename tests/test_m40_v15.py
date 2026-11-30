from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.amp_trainer import make_cosine_schedules, to_bf16, to_fp32
from brec.brec_v15 import (
    BReCV15Model,
    StaticBReCV15Engine,
    make_v15_18m_config,
    make_v15_50m_config,
    make_v15_7m_config,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config
from brec.normuon import NorMuon
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m36_v15_r4_lab import make_m36_normuon_filter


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


def test_1_brec_v15_budgets_7m_18m_50m_zero_dim_filter_and_strict_causality():
    print("\n=== M40 TEST 1: Production BReC-v15 7M/18M/50M Budgets, 0-Dim Guard, Zero Filter Leak, & Strict Causality ===")
    mx.random.seed(7)
    vb8 = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    vb16 = np.random.randint(32, 122, (16384, 16), dtype=np.int32)
    m7 = BReCV15Model(make_v15_7m_config(), vb8)
    m18 = BReCV15Model(make_v15_18m_config(), vb8)
    m50 = BReCV15Model(make_v15_50m_config(vocab_size=16384), vb16)
    for mdl in (m7, m18, m50):
        assert_no_zero_dim_params(mdl)
    p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
    p18 = sum(v.size for _, v in tree_flatten(m18.trainable_parameters()))
    p50 = sum(v.size for _, v in tree_flatten(m50.trainable_parameters()))
    flt7 = make_m36_normuon_filter(8192)
    bad = [k for k, v in tree_flatten(m7.trainable_parameters()) if flt7(k, v) and any(t in k.lower() for t in ("emb", "canon", "fg2_gate", "fg2_alpha", "sink"))]
    print(f"  BReC-v15 Budgets -> 7M={p7/1e6:.2f}M | 18M={p18/1e6:.2f}M | 50M={p50/1e6:.2f}M | filter_leaks={bad}")
    assert not bad and 7.00 <= p7 / 1e6 <= 7.20 and 19.0 <= p18 / 1e6 <= 20.5 and 47.0 <= p50 / 1e6 <= 53.0

    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16, fg2_chunk_size=16,
    )
    m = BReCV15Model(cfg, vb)
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.fg2_branch.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.5
    mx.eval(m.parameters())

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, cfg.vocab_size, (2, 20), dtype=mx.int32)], axis=1)
    for r_m in (1, 2, 3):
        y1, y2 = m(x1, n_loops_override=r_m, use_checkpoint=False), m(x2, n_loops_override=r_m, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())
        print(f"  [R={r_m}] causality_leak={leak:.2e}")
        assert leak < 1e-5


def test_2_brec_v15_checkpoint_grad_parity():
    print("\n=== M40 TEST 2: Production BReC-v15 mx.checkpoint Exact Grad Parity (<1e-4) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16, fg2_chunk_size=16,
    )
    m = BReCV15Model(cfg, vb)
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.fg2_branch.fg2_gate_alpha.bias = mx.random.normal((64,)) * 2.5
    mx.eval(m.parameters())

    x = mx.random.randint(0, cfg.vocab_size, (2, 40), dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=False)[0])(m, x)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=True)[0])(m, x)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    print(f"  ckpt_gdiff={gdiff:.2e}")
    assert gdiff < 1e-4


def test_3_static_brec_v15_engine_exact_parity_subchunk_and_crosschunk():
    print("\n=== M40 TEST 3: StaticBReCV15Engine Exact Parity (<1e-4) Sub-Chunk (10->24) & Cross-Chunk (21->40, C=16) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, fg2_heads=4, fg2_d_head=24, fg2_chunk_size=16,
    )
    m = BReCV15Model(cfg, vb)
    for blk in (m.prelude, m.rec.loop_local, m.rec.loop_global, m.coda):
        blk.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
        blk.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.fg2_branch.fg2_gate_alpha.bias = mx.random.normal((4 * 24,)) * 2.5
    m.fg2_branch.fg2_alpha_scale = mx.random.normal((4, 24)) * 0.8
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m.parameters())

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n" * 4).ids[:40]
    x_full = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for pre_t, total_t in ((10, 24), (21, 40)):
        x = x_full[:, :total_t]
        for r_m in (2, 3):
            full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
            eng = StaticBReCV15Engine(m, global_cap=64)
            l_pre, st = eng.prefill(x[:, :pre_t], n_loops=r_m)
            parts = [l_pre[0]] + [eng.decode_one(int(ids[t]), st)[None, :] for t in range(pre_t, total_t)]
            inc_l = mx.concatenate(parts, axis=0)[None, :, :]
            mx.eval(full_l, inc_l)
            err = float(mx.max(mx.abs(full_l - inc_l)).item())
            print(f"  [PARCAE+KDA prefill={pre_t}->total={total_t}, Fused R={r_m}] max_logit_diff = {err:.2e}")
            assert err < 1e-4


def test_4_brec_v15_7m_amp_converges_on_real_mc8k():
    print("\n=== M40 TEST 4: BReC-v15-7M Real mc8k_v3 Compiled FP32-Master AMP Convergence Across R=1->2->3 ===")
    data_dir = Path("data/mix_250mb")
    tok, tr, _, _, _, _, _ = load_mc8k_data(data_dir)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    mx.random.seed(42)
    cfg = make_v15_7m_config(seq_len=64)
    m = BReCV15Model(cfg, vb_np)
    mp = to_fp32(m.trainable_parameters())
    mx.eval(mp)
    m.set_dtype(mx.bfloat16)
    m.update(to_bf16(mp))
    mx.eval(m.parameters())

    muon_s, adam_s = make_cosine_schedules(2.0e-3, 1.2e-3, 12, 3, 0.05)
    flt = make_m36_normuon_filter(cfg.vocab_size)
    opt = optim.MultiOptimizer(
        [NorMuon(learning_rate=muon_s, weight_decay=0.08), optim.AdamW(learning_rate=adam_s, weight_decay=0.1)],
        [flt],
    )
    opt.init(mp)
    mx.eval(opt.state)

    def apply_fn(master_p, g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        nm = opt.apply_gradients(grads, master_p)
        m.update(to_bf16(nm))
        return nm, gn

    c_apply = mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])
    seq = np.asarray(tr[:64], dtype=np.int32)
    x = mx.array(np.repeat(seq[None, :], 2, axis=0), dtype=mx.int32)

    bpbs = []
    for r_p in (1, 2, 3):
        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=r_p, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        for _ in range(3):
            l0, b0, g0 = c_grad(x); mx.eval(l0, b0, g0)
            l1, b1, g1 = c_grad(x); mx.eval(l1, b1, g1)
            mp, gn = c_apply(mp, to_fp32(g0), to_fp32(g1)); mx.eval(mp, m.state, opt.state, gn)
            bpbs.append(round(float(b0.item()), 3))
    print(f"  Real mc8k_v3 BReC-v15-7M AMP Progressive BPBs={bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.8
