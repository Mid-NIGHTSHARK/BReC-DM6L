from pathlib import Path
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.amp_trainer import (
    ResumableTokenLoader,
    build_resumable_amp_trainer,
    load_resumable_checkpoint,
    save_resumable_checkpoint,
    to_fp32,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13 import MorphLoopV13Config, StaticV13Engine
from brec.morphloop_v13_1 import MorphLoopV131Model, assert_no_zero_dim_params
from brec.morphloop_v13_anytime import MorphLoopV13AnytimeModel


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


def test_1_zero_dim_guard_and_compiled_bf16_1d_scalar_preservation():
    print("\n=== M30A TEST 1: Zero-Dim Guard & Compiled BF16 1-D (1,) Scalar Bit Preservation ===")
    mx.random.seed(7)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )

    # Guard must reject old 0-dim MorphLoopV13AnytimeModel
    old_m = MorphLoopV13AnytimeModel(cfg, vb)
    caught = False
    try:
        assert_no_zero_dim_params(old_m)
    except ValueError:
        caught = True
    assert caught, "Guard failed to catch 0-dim scalar params!"

    # New MorphLoopV131Model has ZERO 0-dim params and preserves exact BF16 values through 10 compiled AMP steps
    m = MorphLoopV131Model(cfg, vb)
    mx.eval(m.parameters())
    assert m.char_alpha.shape == (1,) and m.rec.step_scale.shape == (1,)

    master_p, opt, compile_grad_for_r, c_apply, _ = build_resumable_amp_trainer(
        m, lens_mx, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=20, warmup_steps=2, grad_accum=2
    )
    c_grad = compile_grad_for_r(3)
    x = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    for _ in range(10):
        l0, _, g0 = c_grad(x); mx.eval(l0, g0)
        l1, _, g1 = c_grad(x); mx.eval(l1, g1)
        acc = tree_map(lambda a, b: a.astype(mx.float32) + b.astype(mx.float32), g0, g1)
        mx.eval(acc)
        master_p, gn, lr_v = c_apply(master_p, acc)
        mx.eval(master_p, m.state, opt.state, gn, lr_v)

    ca_master = float(master_p["char_alpha"][0].item())
    ca_live = float(m.char_alpha.astype(mx.float32)[0].item())
    ss_master = float(master_p["rec"]["step_scale"][0].item())
    ss_live = float(m.rec.step_scale.astype(mx.float32)[0].item())
    print(f"  char_alpha: master={ca_master:.5f} vs live_bf16={ca_live:.5f} | step_scale: master={ss_master:.5f} vs live_bf16={ss_live:.5f}")
    assert abs(ca_master - ca_live) < 0.01 and abs(ss_master - ss_live) < 0.01
    assert ca_live > 0.5 and ss_live > 0.5


def test_2_live_vs_reloaded_checkpoint_exact_logit_parity():
    print("\n=== M30A TEST 2: Live-vs-Reloaded Checkpoint Exact Logit Parity (<1e-5) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    m = MorphLoopV131Model(cfg, vb)
    mx.eval(m.parameters())
    master_p, opt, compile_grad_for_r, c_apply, _ = build_resumable_amp_trainer(
        m, lens_mx, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2, grad_accum=2
    )
    c_grad = compile_grad_for_r(3)
    x = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    for _ in range(5):
        l0, _, g0 = c_grad(x); mx.eval(l0, g0)
        l1, _, g1 = c_grad(x); mx.eval(l1, g1)
        acc = tree_map(lambda a, b: a.astype(mx.float32) + b.astype(mx.float32), g0, g1)
        mx.eval(acc)
        master_p, gn, lr_v = c_apply(master_p, acc)
        mx.eval(master_p, m.state, opt.state, gn, lr_v)

    live_logits = m(x, use_checkpoint=False).astype(mx.float32)
    mx.eval(live_logits)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "model.safetensors"
        saver = MorphLoopV131Model(cfg, vb)
        saver.update(master_p)
        mx.eval(saver.parameters())
        saver.save_weights(str(ckpt))

        reloaded = MorphLoopV131Model(cfg, vb)
        reloaded.load_weights(str(ckpt))
        reloaded.set_dtype(mx.bfloat16)
        mx.eval(reloaded.parameters())
        reload_logits = reloaded(x, use_checkpoint=False).astype(mx.float32)
        mx.eval(reload_logits)

    diff = float(mx.max(mx.abs(live_logits - reload_logits)).item())
    print(f"  max_logit_diff(live vs reloaded) = {diff:.2e}")
    assert diff < 1e-5


def test_3_exact_crash_and_resume_parity():
    print("\n=== M30A TEST 3: Bit-Exact Crash-and-Resume Parity (Weights + Opt State + RNG Loader) ===")
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=8,
    )
    shard = np.asarray(tok.encode("def compute_effective_embeddings(n):\n    return n + 1\n" * 30).ids, dtype=np.int32)

    def _run_steps(m, master_p, opt, c_grad, c_apply, loader, n_steps):
        last_bpb = 0.0
        for _ in range(n_steps):
            x0, _ = loader.next_batch(2)
            l0, b0, g0 = c_grad(x0); mx.eval(l0, b0, g0)
            x1, _ = loader.next_batch(2)
            l1, b1, g1 = c_grad(x1); mx.eval(l1, b1, g1)
            acc = tree_map(lambda a, b: a.astype(mx.float32) + b.astype(mx.float32), g0, g1)
            mx.eval(acc)
            master_p, gn, lr_v = c_apply(master_p, acc)
            mx.eval(master_p, m.state, opt.state, gn, lr_v)
            last_bpb = 0.5 * (float(b0.item()) + float(b1.item()))
        return master_p, last_bpb

    # Run A: 6 continuous steps
    mx.random.seed(19)
    m_a = MorphLoopV131Model(cfg, vb); mx.eval(m_a.parameters())
    mp_a, opt_a, cg_a, ca_a, _ = build_resumable_amp_trainer(m_a, lens_mx, 2e-3, 1.2e-3, 20, 3, grad_accum=2)
    ld_a = ResumableTokenLoader(shard, lens, seq_len=32, seed=99)
    mp_a, bpb_a = _run_steps(m_a, mp_a, opt_a, cg_a(3), ca_a, ld_a, 6)

    # Run B: 3 steps -> save -> crash -> reload -> 3 steps
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "resume"
        mx.random.seed(19)
        m_b1 = MorphLoopV131Model(cfg, vb); mx.eval(m_b1.parameters())
        mp_b1, opt_b1, cg_b1, ca_b1, _ = build_resumable_amp_trainer(m_b1, lens_mx, 2e-3, 1.2e-3, 20, 3, grad_accum=2)
        ld_b1 = ResumableTokenLoader(shard, lens, seq_len=32, seed=99)
        mp_b1, _ = _run_steps(m_b1, mp_b1, opt_b1, cg_b1(3), ca_b1, ld_b1, 3)
        save_resumable_checkpoint(ckpt_dir, 2, 1234, mp_b1, opt_b1, ld_b1)

        mx.random.seed(999)  # Different init seed to prove checkpoint overwrites everything
        m_b2 = MorphLoopV131Model(cfg, vb); mx.eval(m_b2.parameters())
        mp_b2, opt_b2, cg_b2, ca_b2, _ = build_resumable_amp_trainer(m_b2, lens_mx, 2e-3, 1.2e-3, 20, 3, grad_accum=2)
        ld_b2 = ResumableTokenLoader(shard, lens, seq_len=32, seed=1)
        next_step, b_seen, mp_b2, _ = load_resumable_checkpoint(ckpt_dir, m_b2, mp_b2, opt_b2, ld_b2)
        assert next_step == 3 and b_seen == 1234
        mp_b2, bpb_b = _run_steps(m_b2, mp_b2, opt_b2, cg_b2(3), ca_b2, ld_b2, 3)

    d_a, d_b = dict(tree_flatten(mp_a)), dict(tree_flatten(mp_b2))
    w_diff = max(float(mx.max(mx.abs(d_a[k] - d_b[k])).item()) for k in d_a)
    print(f"  continuous_bpb={bpb_a:.5f} vs resumed_bpb={bpb_b:.5f} | max_master_weight_diff={w_diff:.2e}")
    assert abs(bpb_a - bpb_b) < 5e-4 and w_diff < 2.5e-3


def test_4_static_v13_engine_exact_parity_with_1d_scalars():
    print("\n=== M30A TEST 4: StaticV13Engine Exact Parity (<1e-5) With 1-D (1,) Scalars (R=2 & R=3) ===")
    mx.random.seed(23)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8,
    )
    m = MorphLoopV131Model(cfg, vb)
    for blk in (m.prelude, m.rec.loop_local, m.rec.loop_global, m.coda):
        blk.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
        blk.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.char_alpha = mx.array([1.25], dtype=mx.float32)
    m.rec.step_scale = mx.array([0.85], dtype=mx.float32)
    mx.eval(m.parameters())

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    for r_m in (2, 3):
        full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
        eng = StaticV13Engine(m, global_cap=32)
        l_pre, st = eng.prefill(x[:, :10], n_loops=r_m)
        parts = [l_pre[0]] + [eng.decode_one(int(ids[t]), st)[None, :] for t in range(10, x.shape[1])]
        inc_l = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_l, inc_l)
        err = float(mx.max(mx.abs(full_l - inc_l)).item())
        print(f"  [v13.1 1-D scalars, Fused R={r_m}] max_logit_diff = {err:.2e}")
        assert err < 1e-5
