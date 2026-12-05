"""Pre-flight verification tests for Milestone 61 (Stabilized Flagship BReC-DM6L-v2-50M)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, make_v2_optimizer_filters, summarize_optimizer_partition
from brec.brec_dm6l_m60 import StaticBReCDM6LM60Engine
from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel, build_dm6l_v2_50m_model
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


def _make_toy_50m_v2(v_sz: int, vb_np: np.ndarray, seq_len: int = 64, mtp_weight: float = 0.5) -> BReCDM6LV250MModel:
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=384, swa_window=16, seq_len=seq_len,
        mtp_weight=mtp_weight, use_checkpoint=False,
    )
    return BReCDM6LV250MModel(
        cfg, vb_np, fg2_heads=4, fg2_d_head=16, fg2_chunk_size=32, engram_d_emb_head=24,
        engram_bigram_sizes=(521, 509, 503, 499), engram_trigram_sizes=(1031, 1021, 1019, 1013),
        z_loss_weight=1e-4,
    )


def test_1_m61_50m_v2_budget_0dim_and_optimizer_partition():
    vb = np.zeros((16384, 16), dtype=np.int32)
    is_nm, is_awd = make_v2_optimizer_filters(16384)
    m, _ = build_dm6l_v2_50m_model(vb, seq_len=704, vocab_size=16384, use_checkpoint=False)
    assert_no_zero_dim_params(m)
    part = summarize_optimizer_partition(m.trainable_parameters(), 16384)
    flat = dict(tree_flatten(m.trainable_parameters()))
    act = (part["total"] - m.engram_g2.engram_emb_table.weight.size - m.engram_g4.engram_emb_table.weight.size) / 1e6
    print(
        f"\n  [50M-v2] Total={part['total']/1e6:.2f}M (Active={act:.2f}M) | NorMuon={part['normuon']/1e6:.2f}M | "
        f"AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}"
    )
    assert 60.5e6 <= part["total"] <= 61.5e6
    assert abs(float(m.effective_char_alpha()[0].item()) - 1.0) < 1e-6
    assert "char_alpha_logit" in part["nowd_keys"]
    assert is_awd("engram_g2.engram_emb_table.weight", flat["engram_g2.engram_emb_table.weight"])
    assert is_awd("engram_g4.engram_emb_table.weight", flat["engram_g4.engram_emb_table.weight"])
    assert not is_nm("engram_g2.engram_emb_table.weight", flat["engram_g2.engram_emb_table.weight"])
    assert is_nm("engram_g2.w_k.weight", flat["engram_g2.w_k.weight"])
    assert is_nm("engram_g4.w_v.weight", flat["engram_g4.w_v.weight"])


def test_2_m61_bounded_char_alpha_and_z_loss():
    mx.random.seed(801)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    m = _make_toy_50m_v2(v_sz, vb_np, seq_len=32, mtp_weight=0.0)
    m.char_alpha_logit = mx.array([50.0], dtype=mx.float32)
    assert 1.999 <= float(m.effective_char_alpha()[0].item()) <= 2.0
    m.char_alpha_logit = mx.array([-50.0], dtype=mx.float32)
    assert 0.0 <= float(m.effective_char_alpha()[0].item()) <= 1e-6
    m.char_alpha_logit = mx.zeros((1,), dtype=mx.float32)

    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)
    l_with_z, bpb_z, _ = m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)
    l_no_z, bpb_noz, _ = m.compute_loss(x, lens_mx, include_mtp=False, use_checkpoint=False)
    mx.eval(l_with_z, l_no_z, bpb_z, bpb_noz)
    assert abs(float(bpb_z.item()) - float(bpb_noz.item())) < 1e-6
    assert float(l_with_z.item()) > float(l_no_z.item())


def test_3_m61_causality_and_static_engine_parity():
    mx.random.seed(802)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)

    m = _make_toy_50m_v2(v_sz, vb_np)
    m.char_alpha_logit = mx.array([0.4], dtype=mx.float32)
    m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
    m.fg2_branch.fg2_gate_bk.bias = mx.full(m.fg2_branch.fg2_gate_bk.bias.shape, 1.3, dtype=mx.float32)
    m.engram_g2.engram_conv_w = mx.random.normal(m.engram_g2.engram_conv_w.shape) * 0.05
    m.engram_g4.engram_conv_w = mx.random.normal(m.engram_g4.engram_conv_w.shape) * 0.05
    for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
        blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
        blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
    mx.eval(m.parameters())

    x1 = mx.random.randint(0, v_sz, (1, 44), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :22], (x1[:, 22:] + 1) % v_sz], axis=1)
    leak = float(mx.max(mx.abs(m(x1, use_checkpoint=False)[:, :22, :] - m(x2, use_checkpoint=False)[:, :22, :])).item())
    assert leak < 1e-5, f"M61 causality leak: {leak}"

    eng = StaticBReCDM6LM60Engine(m, global_cap=64)
    full = m(x1, use_checkpoint=False)
    lp, st = eng.prefill(x1[:, :20])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
    argmax_ok = int(mx.argmax(lp[0, -1, :]).item()) == int(mx.argmax(full[0, 19, :]).item())
    for t in range(20, 44):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
        argmax_ok = argmax_ok and (int(mx.argmax(lt).item()) == int(mx.argmax(full[0, t, :]).item()))
    print(f"\n  [M61 50M-v2 causality={leak:.2e} | StaticEngine 20->44 diff={md:.2e} | argmax_exact={argmax_ok}] PASSED")
    assert md < 2e-4
    assert argmax_ok


def test_4_m61_compiled_amp_v2_convergence_and_liveness():
    mx.random.seed(803)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    m = _make_toy_50m_v2(v_sz, vb_np, seq_len=32)
    master = to_fp32(m.trainable_parameters())
    m.set_dtype(mx.bfloat16)
    m.update(to_bf16(master))
    mx.eval(master, m.parameters())

    init_snap = {k: mx.array(v) for k, v in tree_flatten(master)}
    opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=1.2e-3, adam_lr=7.5e-4, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(m, lambda mod, inp: mod.compute_loss(inp, lens_mx, include_mtp=True, use_checkpoint=False)[:2])
    def _micro(inp):
        (loss, bpb), g = vg(m, inp)
        return loss, bpb, g
    def _apply(mp, g):
        g, gn = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, mp)
        m.update(to_bf16(nm))
        return nm, gn
    c_grad = mx.compile(_micro, inputs=[m.state], outputs=[m.state])
    c_apply = mx.compile(_apply, inputs=[m.state, opt.state], outputs=[m.state, opt.state])

    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)
    bpbs = []
    for _ in range(8):
        loss, bpb, g = c_grad(x)
        mx.eval(loss, bpb, g)
        master, gn = c_apply(master, to_fp32(g))
        mx.eval(master, m.state, opt.state, gn)
        assert np.isfinite(float(bpb.item())) and np.isfinite(float(gn.item()))
        bpbs.append(round(float(bpb.item()), 3))

    final_snap = dict(tree_flatten(master))
    for k in ("char_alpha_logit", "fg2_branch.o_proj.weight", "engram_g2.engram_emb_table.weight", "engram_g4.engram_emb_table.weight"):
        moved = float(mx.max(mx.abs(final_snap[k] - init_snap[k])).item())
        assert moved > 1e-5, f"Param {k} stayed dead: {moved}"
    print(f"\n  [M61 50M-v2 compiled AMP v2 BPBs] {bpbs} | diag={m.diagnostic_metrics()}")
    assert bpbs[-1] < bpbs[0] - 0.25
