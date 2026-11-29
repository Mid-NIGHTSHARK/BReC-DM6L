from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13 import MorphLoopV13Config, MorphLoopV13Model, StaticV13Engine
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


def test_1_v13_budget_and_strict_causality_r1_r2_r3():
    print("\n=== M28B TEST 1: BReC-v13 Budget (~6.84M) & Strict 0.00e+00 Causality (R=1,2,3) ===")
    mx.random.seed(7)
    cfg = MorphLoopV13Config()
    m = MorphLoopV13Model(cfg, np.random.randint(32, 122, (cfg.vocab_size, 16), dtype=np.int32))
    # Activate non-zero Canon weights to test all 4 causal taps
    m.prelude.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.rec.loop_local.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.rec.loop_global.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    mx.eval(m.parameters())
    tot = m.count_parameters()["total"]
    print(f"  BReC-v13 Total={tot/1e6:.3f}M")
    assert 6.80 <= tot / 1e6 <= 6.95

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    for r_m in (1, 2, 3):
        y1, y2 = m(x1, n_loops_override=r_m, use_checkpoint=False), m(x2, n_loops_override=r_m, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
        print(f"  [R={r_m}] causality_leak={leak:.2e}")
        assert leak < 1e-5


def test_2_v13_checkpoint_grad_parity():
    print("\n=== M28B TEST 2: BReC-v13 mx.checkpoint Exact Grad Parity (<1e-4) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV13Config(vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, id_rank=64, char_hidden=64, swa_window=8)
    m = MorphLoopV13Model(cfg, vb)
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.02
    mx.eval(m.parameters())

    xs = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)
    l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=False)[0])(m, xs)
    l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, use_checkpoint=True)[0])(m, xs)
    mx.eval(l_no, g_no, l_ck, g_ck)
    d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
    gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
    print(f"  ckpt_gdiff={gdiff:.2e}")
    assert gdiff < 1e-4


def test_3_static_v13_engine_exact_parity_r2_and_r3_with_active_canon_v0_sink():
    print("\n=== M28B TEST 3: StaticV13Engine Exact Parity (<1e-5) for Fused R=2 & R=3 Past Window ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV13Config(vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=96, char_hidden=96, swa_window=8)
    m = MorphLoopV13Model(cfg, vb)
    # Activate non-zero Canon-k4 weights, V0 gates, and Sink_V so every single path is stress-tested!
    for blk in (m.prelude, m.rec.loop_local, m.rec.loop_global, m.coda):
        blk.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
        blk.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m.parameters())

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for r_m in (2, 3):
        full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
        eng = StaticV13Engine(m, global_cap=32)
        l_pre, st = eng.prefill(x[:, :10], n_loops=r_m)
        parts = [l_pre[0]]
        for t in range(10, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), st)[None, :])
        inc_l = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_l, inc_l)
        err = float(mx.max(mx.abs(full_l - inc_l)).item())
        print(f"  [Fused R={r_m}, W=8, L=24] StaticV13Engine max_logit_diff = {err:.2e}")
        assert err < 1e-5


def test_4_v13_progressive_r123_with_normuon_trains_cleanly():
    print("\n=== M28B TEST 4: BReC-v13 Progressive R=1->2->3 + Compiled NorMuon Trains Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2, d_ffn=384, id_rank=96, char_hidden=96, swa_window=16)
    m = MorphLoopV13Model(cfg, vb)
    mx.eval(m.parameters())

    flt = make_v12_1_muon_filter(cfg.vocab_size)
    bad = [k for k, v in tree_flatten(m.trainable_parameters()) if flt(k, v) and (max(v.shape) >= cfg.vocab_size or "canon" in k or "emb" in k)]
    assert not bad, f"Leaked into NorMuon: {bad}"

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
    for r_phase in (1, 2, 3):
        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, n_loops_override=r_phase, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        for _ in range(3):
            loss, bpb, grads = c_grad(x)
            mx.eval(loss, bpb, grads)
            gn = c_apply(grads)
            mx.eval(m.state, opt.state, gn)
            bpbs.append(round(float(bpb.item()), 3))
    print(f"  BReC-v13 Progressive BPBs={bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.6
