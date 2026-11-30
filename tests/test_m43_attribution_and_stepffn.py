"""Pre-flight verification tests for Milestone 43 (FairHybridFG2 & BReCV14StepFFN)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_v14_stepffn import (
    BReCV14StepFFNConfig,
    BReCV14StepFFNModel,
    StaticBReCV14StepFFNEngine,
    make_v14_stepffn_7m_config,
)
from brec.fair_hybrid import FairHybridConfig
from brec.fair_hybrid_fg2 import (
    FairHybridFG2DenseModel,
    StaticFairHybridFG2Engine,
    make_fair_hybrid_11m_fg2_config,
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


def test_1_m43_budgets_0dim_and_optimizer_partition():
    vb = np.zeros((8192, 16), dtype=np.int32)
    m_fg2 = FairHybridFG2DenseModel(make_fair_hybrid_11m_fg2_config(), vb)
    m_sffn = BReCV14StepFFNModel(make_v14_stepffn_7m_config(), vb)
    assert_no_zero_dim_params(m_fg2)
    assert_no_zero_dim_params(m_sffn)

    p_fg2 = summarize_optimizer_partition(m_fg2.trainable_parameters(), 8192)
    p_sffn = summarize_optimizer_partition(m_sffn.trainable_parameters(), 8192)
    print(
        f"\n  Budgets -> FairHybrid11M+FG2={p_fg2['total']/1e6:.2f}M (NM={p_fg2['normuon']/1e6:.2f}M) | "
        f"BReC-v14-StepFFN={p_sffn['total']/1e6:.2f}M (NM={p_sffn['normuon']/1e6:.2f}M, nowd={p_sffn['adam_nowd']})"
    )
    assert 11.3e6 <= p_fg2["total"] <= 11.6e6
    assert 7.55e6 <= p_sffn["total"] <= 7.75e6
    for k in ("step_ffn_local.0.norm.weight", "step_ffn_global.2.norm.weight", "char_alpha", "rec.step_scale"):
        assert k in p_sffn["nowd_keys"], f"{k} must be in wd=0.0 group!"


def test_2_fair_hybrid_fg2_causality_ckpt_and_static_engine_parity():
    mx.random.seed(41)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
    )
    model = FairHybridFG2DenseModel(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    mx.eval(model.parameters())

    # Causality
    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)
    leak = float(mx.max(mx.abs(model(x1, use_checkpoint=False)[:, :20, :] - model(x2, use_checkpoint=False)[:, :20, :])).item())
    assert leak < 1e-5, f"FairHybridFG2 causality leak: {leak}"

    # Checkpoint grad parity (including checkpointed fg2_branch)
    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"FairHybridFG2 ckpt grad parity failed: {gdiff}"

    # Static engine parity across chunk boundary (C=32: prefill=20 -> total=40)
    eng = StaticFairHybridFG2Engine(model, global_cap=64)
    full = model(x1, use_checkpoint=False)
    lp, st = eng.prefill(x1[:, :20])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
    for t in range(20, 40):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [FairHybridFG2 causality={leak:.2e} | ckpt_gdiff={gdiff:.2e} | cross-chunk 20->40 diff={md:.2e}] PASSED")
    assert md < 1e-4, f"StaticFairHybridFG2Engine parity failed: {md}"


def test_3_stepffn_causality_ckpt_and_static_engine_parity():
    mx.random.seed(43)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = BReCV14StepFFNConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
        fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, step_ffn_rank=32, n_step_adapters=3,
    )
    model = BReCV14StepFFNModel(cfg, vb_np)
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    for ad in list(model.step_ffn_local) + list(model.step_ffn_global):
        ad.w_down.weight = mx.random.normal(ad.w_down.weight.shape) * 0.05
    mx.eval(model.parameters())

    # Causality for R=1,2,3,4 (also verifies R=4 clamping works)
    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)
    for r in (1, 2, 3, 4):
        leak = float(mx.max(mx.abs(model(x1, n_loops_override=r, use_checkpoint=False)[:, :20, :] - model(x2, n_loops_override=r, use_checkpoint=False)[:, :20, :])).item())
        assert leak < 1e-5, f"StepFFN causality leak at R={r}: {leak}"

    # Checkpoint grad parity
    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss_with_anytime(x, lens_mx, include_mtp=True, n_loops_override=3, use_checkpoint=False)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss_with_anytime(x, lens_mx, include_mtp=True, n_loops_override=3, use_checkpoint=True)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"StepFFN ckpt grad parity failed: {gdiff}"

    # Static engine parity across C=32 chunk boundary for BOTH Fused R=2 & Fused R=3
    eng = StaticBReCV14StepFFNEngine(model, global_cap=64)
    for r in (2, 3):
        full = model(x1, n_loops_override=r, use_checkpoint=False)
        lp, st = eng.prefill(x1[:, :20], n_loops=r)
        md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
        for t in range(20, 40):
            lt = eng.decode_one(int(x1[0, t].item()), st)
            md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
        print(f"\n  [StepFFN StaticEngine R={r} cross-chunk 20->40] max_diff={md:.2e}")
        assert md < 1e-4, f"StaticBReCV14StepFFNEngine R={r} parity failed: {md}"
    print(f"  [StepFFN ckpt_gdiff={gdiff:.2e}] PASSED")


def test_4_compiled_amp_v2_convergence_and_adapter_liveness():
    mx.random.seed(47)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = BReCV14StepFFNConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=32,
        fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, step_ffn_rank=32, n_step_adapters=3,
    )
    model = BReCV14StepFFNModel(cfg, vb_np)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss_with_anytime(x, lens_mx, include_mtp=True, n_loops_override=3, use_checkpoint=True)[:2])
    def _micro(x):
        (loss, bpb), g = vg(model, x)
        return loss, bpb, g
    def _apply(mp, g):
        g, _ = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, mp)
        model.update(to_bf16(nm))
        return nm
    c_grad = mx.compile(_micro, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(_apply, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)
    bpbs = []
    for _ in range(8):
        loss, bpb, g = c_grad(x)
        mx.eval(loss, bpb, g)
        master = c_apply(master, to_fp32(g))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))

    # Confirm zero-init step_ffn adapters actually woke up and learned non-zero weights!
    max_w = max(float(mx.max(mx.abs(ad.w_down.weight.astype(mx.float32))).item()) for ad in list(model.step_ffn_local) + list(model.step_ffn_global))
    print(f"\n  [StepFFN compiled AMP v2 BPBs] {bpbs} | max_adapter_w_down={max_w:.4f}")
    assert bpbs[-1] < bpbs[0] - 0.5, f"StepFFN AMP v2 failed to converge: {bpbs}"
    assert max_w > 1e-4, f"Zero-init StepFFN adapters stayed dead: {max_w}"
