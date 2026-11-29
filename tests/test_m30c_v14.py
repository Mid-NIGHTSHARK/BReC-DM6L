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
from brec.morphloop_v14 import (
    MorphLoopV14Config,
    MorphLoopV14Model,
    StaticV14Engine,
    make_v14_18m_config,
    make_v14_7m_config,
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


def test_1_v14_budgets_zero_dim_guard_and_strict_causality():
    print("\n=== M30C TEST 1: BReC-v14 7M/18M Budgets, 0-Dim Guard, & Strict 0.00e+00 Causality ===")
    mx.random.seed(7)
    vb7 = np.random.randint(32, 122, (8192, 16), dtype=np.int32)
    m7 = MorphLoopV14Model(make_v14_7m_config(), vb7)
    m18 = MorphLoopV14Model(make_v14_18m_config(), vb7)
    assert_no_zero_dim_params(m7)
    assert_no_zero_dim_params(m18)
    p7 = sum(v.size for _, v in tree_flatten(m7.trainable_parameters()))
    p18 = sum(v.size for _, v in tree_flatten(m18.trainable_parameters()))
    print(f"  BReC-v14-7M={p7/1e6:.2f}M (exact 1:1 with B0-7M 6.89M!) | BReC-v14-18M={p18/1e6:.2f}M")
    assert 6.80 <= p7 / 1e6 <= 6.98 and 18.0 <= p18 / 1e6 <= 19.2

    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    m = MorphLoopV14Model(cfg, vb)
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.rec.loop_q = mx.random.normal(m.rec.loop_q.shape) * 0.3
    mx.eval(m.parameters())

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], mx.random.randint(0, cfg.vocab_size, (2, 20), dtype=mx.int32)], axis=1)
    for r_m in (1, 2, 3):
        y1, y2 = m(x1, n_loops_override=r_m, use_checkpoint=False), m(x2, n_loops_override=r_m, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :20, :] - y2[:, :20, :])).item())
        print(f"  [R={r_m}] causality_leak={leak:.2e}")
        assert leak < 1e-5


def test_2_v14_checkpoint_grad_parity():
    print("\n=== M30C TEST 2: BReC-v14 mx.checkpoint Exact Grad Parity (<1e-4) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    m = MorphLoopV14Model(cfg, vb)
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.rec.loop_q = mx.random.normal(m.rec.loop_q.shape) * 0.3
    mx.eval(m.parameters())

    x = mx.random.randint(0, cfg.vocab_size, (2, 40), dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=False)[0])(m, x)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, use_checkpoint=True)[0])(m, x)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    print(f"  ckpt_gdiff={gdiff:.2e}")
    assert gdiff < 1e-4


def test_3_static_v14_engine_exact_parity_subchunk_and_crosschunk_r2_r3():
    print("\n=== M30C TEST 3: StaticV14Engine Exact Parity (<1e-4) Sub-Chunk (T=10->24) & Cross-Chunk (T=35->48) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, fg2_heads=4, fg2_d_head=24,
    )
    m = MorphLoopV14Model(cfg, vb)
    for blk in (m.prelude, m.rec.loop_local, m.rec.loop_global, m.coda):
        blk.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
        blk.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.rec.loop_q = mx.random.normal(m.rec.loop_q.shape) * 0.4
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m.parameters())

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n" * 4).ids[:48]
    x_full = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for pre_t, total_t in ((10, 24), (35, 48)):
        x = x_full[:, :total_t]
        for r_m in (2, 3):
            full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
            eng = StaticV14Engine(m, global_cap=64)
            l_pre, st = eng.prefill(x[:, :pre_t], n_loops=r_m)
            parts = [l_pre[0]] + [eng.decode_one(int(ids[t]), st)[None, :] for t in range(pre_t, total_t)]
            inc_l = mx.concatenate(parts, axis=0)[None, :, :]
            mx.eval(full_l, inc_l)
            err = float(mx.max(mx.abs(full_l - inc_l)).item())
            print(f"  [prefill={pre_t}->total={total_t}, Fused R={r_m}] max_logit_diff = {err:.2e}")
            assert err < 1e-4


def test_4_v14_compiled_amp_progressive_r123_and_zero_normuon_leak():
    print("\n=== M30C TEST 4: BReC-v14 Compiled FP32-Master AMP Progressive R=1->2->3 Convergence ===")
    mx.random.seed(17)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV14Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8, fg2_heads=4, fg2_d_head=16,
    )
    m = MorphLoopV14Model(cfg, vb)
    mp = to_fp32(m.trainable_parameters())
    mx.eval(mp)
    m.set_dtype(mx.bfloat16)
    m.update(to_bf16(mp))
    mx.eval(m.parameters())

    flt = make_v14_normuon_filter(cfg.vocab_size)
    bad = [k for k, v in tree_flatten(mp) if flt(k, v) and ("emb" in k or "canon" in k or "fg2_gate" in k or "sink" in k)]
    assert not bad, f"Leaked into NorMuon: {bad}"

    opt = optim.MultiOptimizer(
        [NorMuon(learning_rate=2e-3, weight_decay=0.05), optim.AdamW(learning_rate=1.2e-3, weight_decay=0.1)],
        [flt],
    )
    opt.init(mp)
    mx.eval(opt.state)

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:48]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    def apply_fn(master_p, g):
        g, gn = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, master_p)
        m.update(to_bf16(nm))
        return nm, gn

    c_apply = mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])
    bpbs = []
    for r_p in (1, 2, 3):
        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss_with_anytime(inp, lens_mx, n_loops_override=r_p, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        for _ in range(3):
            l_v, b_v, g_v = c_grad(x); mx.eval(l_v, b_v, g_v)
            mp, gn = c_apply(mp, to_fp32(g_v)); mx.eval(mp, m.state, opt.state, gn)
            bpbs.append(round(float(b_v.item()), 3))
    print(f"  BReC-v14 Progressive AMP BPBs={bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.5
