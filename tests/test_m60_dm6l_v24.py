"""Pre-flight verification tests for Milestone 60 (FG2 QKV ShortConv-k4 & Iso-Param Dual-Depth Engram)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, make_v2_optimizer_filters, summarize_optimizer_partition
from brec.brec_dm6l_m60 import (
    BReCDM6LM60Model,
    StaticBReCDM6LM60Engine,
    build_m60_model,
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


def _make_toy_m60(v_sz: int, vb_np: np.ndarray, use_sc: bool, use_de: bool, seq_len: int = 64) -> BReCDM6LM60Model:
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=seq_len, use_checkpoint=False,
    )
    return BReCDM6LM60Model(
        cfg, vb_np, use_fg2_shortconv=use_sc, use_dual_engram=use_de,
        fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32, engram_d_emb_head=24,
        engram_bigram_sizes=(521, 509, 503, 499), engram_trigram_sizes=(1031, 1021, 1019, 1013),
    )


def test_1_m60_budgets_0dim_and_optimizer_partition():
    vb = np.zeros((8192, 16), dtype=np.int32)
    is_nm, is_awd = make_v2_optimizer_filters(8192)

    for key in ("dm6l_v24_fg2conv", "dm6l_v24_dualeng"):
        m, _ = build_m60_model(key, seq_len=736, vocab_bytes_np=vb)
        assert_no_zero_dim_params(m)
        part = summarize_optimizer_partition(m.trainable_parameters(), 8192)
        flat = dict(tree_flatten(m.trainable_parameters()))
        print(
            f"\n  [{key}] Total={part['total']/1e6:.2f}M | NorMuon={part['normuon']/1e6:.2f}M | "
            f"AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}"
        )
        assert 14.0e6 <= part["total"] <= 14.2e6
        if key == "dm6l_v24_fg2conv":
            assert is_awd("fg2_branch.qkv_canon.w", flat["fg2_branch.qkv_canon.w"])
            assert not is_nm("fg2_branch.qkv_canon.w", flat["fg2_branch.qkv_canon.w"])
        else:
            assert is_awd("engram_g2.engram_emb_table.weight", flat["engram_g2.engram_emb_table.weight"])
            assert is_awd("engram_g4.engram_emb_table.weight", flat["engram_g4.engram_emb_table.weight"])
            assert is_nm("engram_g2.w_k.weight", flat["engram_g2.w_k.weight"])
            assert is_nm("engram_g4.w_v.weight", flat["engram_g4.w_v.weight"])


def test_2_m60_causality_and_ckpt_grad_parity():
    mx.random.seed(701)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)

    for use_sc, use_de in ((True, False), (False, True)):
        m = _make_toy_m60(v_sz, vb_np, use_sc=use_sc, use_de=use_de)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if use_sc:
            m.fg2_branch.qkv_canon.w = mx.random.normal(m.fg2_branch.qkv_canon.w.shape) * 0.08
        m.engram_g2.engram_conv_w = mx.random.normal(m.engram_g2.engram_conv_w.shape) * 0.05
        if use_de:
            m.engram_g4.engram_conv_w = mx.random.normal(m.engram_g4.engram_conv_w.shape) * 0.05
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        leak = float(mx.max(mx.abs(m(x1, use_checkpoint=False)[:, :20, :] - m(x2, use_checkpoint=False)[:, :20, :])).item())
        assert leak < 1e-5, f"(sc={use_sc},de={use_de}) causality leak: {leak}"

        vg_no = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
        vg_ck = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
        _, g_no = vg_no(m, x1)
        _, g_ck = vg_ck(m, x1)
        mx.eval(g_no, g_ck)
        gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
        print(f"\n  [M60 sc={use_sc} de={use_de}] causality={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert gdiff < 1e-4


def test_3_m60_static_engine_cross_chunk_parity():
    mx.random.seed(702)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    x = mx.random.randint(0, v_sz, (1, 44), dtype=mx.int32)

    for use_sc, use_de in ((True, False), (False, True)):
        m = _make_toy_m60(v_sz, vb_np, use_sc=use_sc, use_de=use_de)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        m.fg2_branch.fg2_gate_bk.bias = mx.full(m.fg2_branch.fg2_gate_bk.bias.shape, 1.3, dtype=mx.float32)
        if use_sc:
            m.fg2_branch.qkv_canon.w = mx.random.normal(m.fg2_branch.qkv_canon.w.shape) * 0.08
        m.engram_g2.engram_conv_w = mx.random.normal(m.engram_g2.engram_conv_w.shape) * 0.05
        if use_de:
            m.engram_g4.engram_conv_w = mx.random.normal(m.engram_g4.engram_conv_w.shape) * 0.05
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        eng = StaticBReCDM6LM60Engine(m, global_cap=64)
        full = m(x, use_checkpoint=False)
        lp, st = eng.prefill(x[:, :20])
        md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
        argmax_ok = int(mx.argmax(lp[0, -1, :]).item()) == int(mx.argmax(full[0, 19, :]).item())
        for t in range(20, 44):
            lt = eng.decode_one(int(x[0, t].item()), st)
            md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
            argmax_ok = argmax_ok and (int(mx.argmax(lt).item()) == int(mx.argmax(full[0, t, :]).item()))
        print(f"\n  [M60 sc={use_sc} de={use_de}] StaticEngine 20->44 diff={md:.2e} | kv_kb={eng.live_kv_fp16_kb(44):.2f} | argmax_exact={argmax_ok}")
        assert md < 2e-4
        assert argmax_ok


def test_4_m60_compiled_amp_v2_convergence_and_liveness():
    mx.random.seed(703)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)

    for use_sc, use_de in ((True, False), (False, True)):
        m = _make_toy_m60(v_sz, vb_np, use_sc=use_sc, use_de=use_de, seq_len=32)
        master = to_fp32(m.trainable_parameters())
        m.set_dtype(mx.bfloat16)
        m.update(to_bf16(master))
        mx.eval(master, m.parameters())

        init_snap = {k: mx.array(v) for k, v in tree_flatten(master)}
        opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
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

        bpbs = []
        for _ in range(8):
            loss, bpb, g = c_grad(x)
            mx.eval(loss, bpb, g)
            master, gn = c_apply(master, to_fp32(g))
            mx.eval(master, m.state, opt.state, gn)
            assert np.isfinite(float(bpb.item())) and np.isfinite(float(gn.item()))
            bpbs.append(round(float(bpb.item()), 3))

        final_snap = dict(tree_flatten(master))
        checks = ["engram_g2.engram_emb_table.weight", "fg2_branch.o_proj.weight"]
        if use_sc:
            checks.append("fg2_branch.qkv_canon.w")
        if use_de:
            checks += ["engram_g4.engram_emb_table.weight", "engram_g4.w_k.weight", "engram_g4.w_v.weight"]
        for k in checks:
            moved = float(mx.max(mx.abs(final_snap[k] - init_snap[k])).item())
            assert moved > 1e-5, f"(sc={use_sc},de={use_de}) param {k} stayed dead: {moved}"
        print(f"\n  [M60 sc={use_sc} de={use_de}] compiled AMP v2 BPBs={bpbs} | diag={m.diagnostic_metrics()}")
        assert bpbs[-1] < bpbs[0] - 0.3
