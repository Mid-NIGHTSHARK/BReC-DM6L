"""Pre-flight verification tests for Milestone 45 (BReC-DM6L-WideFFN & BReC-DM6L-DualFG2)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l import BReCDM6LModel
from brec.brec_dm6l_v2 import (
    BReCDM6LDualFG2Model,
    StaticBReCDM6LDualFG2Engine,
    make_dm6l_dualfg2_9m_config,
    make_dm6l_wide_11m_config,
)
from brec.fair_hybrid import FairHybridConfig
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


def test_1_m45_budgets_0dim_and_optimizer_partition():
    vb = np.zeros((8192, 16), dtype=np.int32)
    m_wide = BReCDM6LModel(make_dm6l_wide_11m_config(), vb)
    m_dual = BReCDM6LDualFG2Model(make_dm6l_dualfg2_9m_config(), vb)
    assert_no_zero_dim_params(m_wide)
    assert_no_zero_dim_params(m_dual)

    p_wide = summarize_optimizer_partition(m_wide.trainable_parameters(), 8192)
    p_dual = summarize_optimizer_partition(m_dual.trainable_parameters(), 8192)
    print(
        f"\n  Budgets -> DM6L-WideFFN={p_wide['total']/1e6:.2f}M (NM={p_wide['normuon']/1e6:.2f}M) | "
        f"DM6L-DualFG2={p_dual['total']/1e6:.2f}M (NM={p_dual['normuon']/1e6:.2f}M, nowd={p_dual['adam_nowd']})"
    )
    assert 10.8e6 <= p_wide["total"] <= 11.1e6
    assert 9.25e6 <= p_dual["total"] <= 9.50e6
    for k in ("fg2_mid.norm.weight", "fg2_mid.out_norm.weight", "fg2_mid.fg2_gate_alpha.bias", "char_alpha", "sink_k"):
        assert k in p_dual["nowd_keys"], f"{k} must be in wd=0.0 group!"


def test_2_dualfg2_causality_ckpt_and_static_engine_parity():
    mx.random.seed(61)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
    )
    model = BReCDM6LDualFG2Model(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    model.fg2_mid.o_proj.weight = mx.random.normal(model.fg2_mid.o_proj.weight.shape) * 0.05
    for blk in (model.local_0, model.local_1, model.local_3, model.local_5, model.global_2, model.global_4):
        blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
        blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
    mx.eval(model.parameters())

    # Causality
    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)
    leak = float(mx.max(mx.abs(model(x1, use_checkpoint=False)[:, :20, :] - model(x2, use_checkpoint=False)[:, :20, :])).item())
    assert leak < 1e-5, f"DualFG2 causality leak: {leak}"

    # Checkpoint grad parity
    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"DualFG2 ckpt grad parity failed: {gdiff}"

    # Static engine parity across BOTH W=16 wrap AND C=32 chunk boundary (20->40)
    eng = StaticBReCDM6LDualFG2Engine(model, global_cap=64)
    full = model(x1, use_checkpoint=False)
    lp, st = eng.prefill(x1[:, :20])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
    for t in range(20, 40):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [DualFG2 causality={leak:.2e} | ckpt_gdiff={gdiff:.2e} | cross-chunk 20->40 diff={md:.2e}] PASSED")
    assert md < 1e-4, f"StaticBReCDM6LDualFG2Engine parity failed: {md}"


def test_3_dualfg2_compiled_amp_v2_convergence_and_liveness():
    mx.random.seed(67)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=32,
    )
    model = BReCDM6LDualFG2Model(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[:2])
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

    mid_w = float(mx.max(mx.abs(model.fg2_mid.o_proj.weight.astype(mx.float32))).item())
    print(f"\n  [DualFG2 compiled AMP v2 BPBs] {bpbs} | fg2_mid_o_proj_max={mid_w:.4f}")
    assert bpbs[-1] < bpbs[0] - 0.5, f"DualFG2 AMP v2 failed to converge: {bpbs}"
    assert mid_w > 1e-4, f"Zero-init fg2_mid stayed dead: {mid_w}"
