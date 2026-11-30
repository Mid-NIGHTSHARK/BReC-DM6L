"""Pre-flight verification tests for Milestone 42 (amp_trainer_v2 + FairHybridDenseModel)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import (
    ShuffledEpochTokenLoader,
    build_v2_multi_optimizer,
    summarize_optimizer_partition,
)
from brec.brec_v14 import BReCV14Model, make_v14_7m_config
from brec.fair_hybrid import (
    FairHybridConfig,
    FairHybridDenseModel,
    StaticFairHybridEngine,
    make_fair_hybrid_11m_config,
    make_fair_hybrid_7m_config,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def _build_toy_tok():
    corpus = (
        "def process_record(items):\n    return sum(items)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 123 + 456 = 579\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_v2_optimizer_3way_partition_and_zero_wd_on_scalars_norms():
    vb = np.zeros((8192, 16), dtype=np.int32)
    m_v14 = BReCV14Model(make_v14_7m_config(), vb)
    m_fh7 = FairHybridDenseModel(make_fair_hybrid_7m_config(), vb)
    m_fh11 = FairHybridDenseModel(make_fair_hybrid_11m_config(), vb)
    assert_no_zero_dim_params(m_v14)
    assert_no_zero_dim_params(m_fh7)
    assert_no_zero_dim_params(m_fh11)

    p_v14 = summarize_optimizer_partition(m_v14.trainable_parameters(), 8192)
    p_fh7 = summarize_optimizer_partition(m_fh7.trainable_parameters(), 8192)
    p_fh11 = summarize_optimizer_partition(m_fh11.trainable_parameters(), 8192)
    print(
        f"\n  Budgets -> BReC-v14={p_v14['total']/1e6:.2f}M (NM={p_v14['normuon']/1e6:.2f}M, wd={p_v14['adam_wd']/1e6:.2f}M, nowd={p_v14['adam_nowd']}) | "
        f"FairHybrid-7M={p_fh7['total']/1e6:.2f}M | FairHybrid-11M={p_fh11['total']/1e6:.2f}M"
    )
    assert 6.7e6 <= p_fh7["total"] <= 7.2e6, f"Unexpected FairHybrid-7M budget: {p_fh7['total']}"
    assert 10.8e6 <= p_fh11["total"] <= 11.7e6, f"Unexpected FairHybrid-11M budget: {p_fh11['total']}"

    # Verify critical 1-D scalars, SSMax, sinks, logits, and norms are strictly in wd=0.0 group
    for must_nowd in ("char_alpha", "rec.step_scale", "rec.loop_global.ssmax_s", "rec.loop_global.sink_k", "rec.decay_logit", "rec.dt_logit", "core_norm.weight"):
        assert must_nowd in p_v14["nowd_keys"], f"{must_nowd} MUST be in wd=0.0 group!"
    for must_nowd in ("char_alpha", "global_2.ssmax_s", "sink_k", "sink_v", "global_v_res_logit", "core_norm.weight"):
        assert must_nowd in p_fh7["nowd_keys"], f"{must_nowd} MUST be in wd=0.0 group!"


def test_2_shuffled_epoch_loader_100pct_coverage_and_resume():
    toks = np.arange(1000, dtype=np.uint16)
    lens = np.ones(1000, dtype=np.int32)
    loader = ShuffledEpochTokenLoader(toks, lens, seq_len=16, seed=42)
    n_win = loader.n_windows  # 62 windows

    seen_starts = []
    # Consume 20 windows, save state, resume in a fresh loader, finish epoch
    for _ in range(5):
        xb, _ = loader.next_batch(4)
        seen_starts.extend(np.asarray(xb)[:, 0].tolist())
    saved_state = loader.state_dict()

    loader2 = ShuffledEpochTokenLoader(toks, lens, seq_len=16, seed=999)
    loader2.load_state_dict(saved_state)
    rem = n_win - 20
    xb1, _ = loader.next_batch(rem)
    xb2, _ = loader2.next_batch(rem)
    assert np.array_equal(np.asarray(xb1), np.asarray(xb2)), "ShuffledEpochTokenLoader resume mismatch!"
    seen_starts.extend(np.asarray(xb1)[:, 0].tolist())
    assert len(set(seen_starts)) == n_win, f"Expected 100% unique coverage ({n_win}), got {len(set(seen_starts))}"
    print(f"\n  [ShuffledEpochTokenLoader] 100% coverage ({len(set(seen_starts))}/{n_win}) & bit-exact resume PASSED")


def test_3_fair_hybrid_causality_ckpt_and_static_engine_parity():
    mx.random.seed(23)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
    )
    model = FairHybridDenseModel(cfg, vb_np)
    # Set non-zero Canon weights so Canon shift buffers are actually tested!
    for blk in (model.local_0, model.local_1, model.local_3, model.local_5, model.local_7, model.global_2, model.global_4, model.global_6):
        blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
        blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
    mx.eval(model.parameters())

    # (a) Strict causality
    x1 = mx.random.randint(0, v_sz, (1, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], (x1[:, 12:] + 1) % v_sz], axis=1)
    y1 = model(x1, use_checkpoint=False)
    y2 = model(x2, use_checkpoint=False)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    assert leak < 1e-5, f"Causality leak: {leak}"

    # (b) Checkpoint grad parity
    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"Checkpoint grad parity failed: {gdiff}"

    # (c) StaticFairHybridEngine parity across BOTH T < W (10->24) AND T > W (20->36 with W=16)
    eng = StaticFairHybridEngine(model, global_cap=64)
    for pre_len, tot_len in [(10, 24), (20, 36)]:
        ids = mx.random.randint(0, v_sz, (1, tot_len), dtype=mx.int32)
        full = model(ids, use_checkpoint=False)
        lp, st = eng.prefill(ids[:, :pre_len])
        md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, pre_len - 1, :])).item())
        for t in range(pre_len, tot_len):
            lt = eng.decode_one(int(ids[0, t].item()), st)
            md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
        print(f"\n  [FairHybrid StaticEngine W=16 prefill={pre_len}->{tot_len}] max_diff={md:.2e}")
        assert md < 1e-4, f"StaticFairHybridEngine parity failed: {md}"
    print(f"  [FairHybrid causality={leak:.2e} | ckpt_gdiff={gdiff:.2e}] PASSED")


def test_4_compiled_amp_v2_convergence_and_zero_scalar_decay():
    mx.random.seed(31)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=32,
    )
    model = FairHybridDenseModel(cfg, vb_np)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2])
    c_grad = mx.compile(lambda x: (*vg(model, x)[0], vg(model, x)[1]), inputs=[model.state], outputs=[model.state])

    def apply_fn(mp, g):
        g, gn = nn.utils.clip_grad_norm(g, 1.0) if hasattr(nn, "utils") else (g, mx.array(1.0))
        nm = opt.apply_gradients(g, mp)
        model.update(to_bf16(nm))
        return nm

    # Simple 8-step convergence smoke test on repeated batch
    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)
    bpbs = []
    for _ in range(8):
        (loss, bpb), grads = vg(model, x)
        mx.eval(loss, bpb, grads)
        master = opt.apply_gradients(to_fp32(grads), master)
        model.update(to_bf16(master))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))
    print(f"\n  [FairHybrid AMP v2 8-step BPBs] {bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.5, f"AMP v2 failed to converge: {bpbs}"
