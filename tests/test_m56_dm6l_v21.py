"""Pre-flight verification tests for Milestone 56 (BReC-DM6L-v2.1 Placement & Gate Decoupling)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, make_v2_optimizer_filters, summarize_optimizer_partition
from brec.brec_dm6l_m56 import (
    BReCDM6LM56Model,
    StaticBReCDM6LM56Engine,
    build_m56_model,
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


def _make_toy_m56(v_sz: int, vb_np: np.ndarray, engram_pos: str, seq_len: int = 64) -> BReCDM6LM56Model:
    cfg = FairHybridConfig(
        vocab_size=v_sz,
        max_token_bytes=16,
        d_char=16,
        char_hidden=64,
        id_rank=64,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ffn=256,
        swa_window=16,
        seq_len=seq_len,
    )
    return BReCDM6LM56Model(
        cfg,
        vb_np,
        engram_pos=engram_pos,
        fg2_heads=2,
        fg2_d_head=16,
        fg2_chunk_size=32,
        engram_d_emb_head=24,
        engram_bigram_sizes=(521, 509, 503, 499),
        engram_trigram_sizes=(1031, 1021, 1019, 1013),
    )


def test_1_m56_budgets_0dim_and_optimizer_partition():
    vb = np.zeros((8192, 16), dtype=np.int32)
    is_nm, is_awd = make_v2_optimizer_filters(8192)

    for key in ("dm6l_v21_l2", "dm6l_v21_l0"):
        m, _ = build_m56_model(key, seq_len=736, vocab_bytes_np=vb)
        assert_no_zero_dim_params(m)
        part = summarize_optimizer_partition(m.trainable_parameters(), 8192)
        flat = dict(tree_flatten(m.trainable_parameters()))
        print(
            f"\n  [{key}] Total={part['total']/1e6:.2f}M | NorMuon={part['normuon']/1e6:.2f}M | "
            f"AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}"
        )
        assert 13.9e6 <= part["total"] <= 14.4e6
        assert is_awd("engram.engram_emb_table.weight", flat["engram.engram_emb_table.weight"])
        assert not is_nm("engram.engram_emb_table.weight", flat["engram.engram_emb_table.weight"])
        assert is_nm("engram.w_k.weight", flat["engram.w_k.weight"])
        assert is_nm("engram.w_v.weight", flat["engram.w_v.weight"])
        assert is_awd("engram.engram_conv_w", flat["engram.engram_conv_w"])
        for k in ("engram.h_norm.weight", "engram.k_norm.weight", "engram.v_norm.weight", "char_alpha"):
            assert k in part["nowd_keys"], f"{k} must be in AdamNoWD!"


def test_2_m56_causality_and_ckpt_grad_parity():
    mx.random.seed(301)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)

    for pos in ("after_local1", "after_local0"):
        m = _make_toy_m56(v_sz, vb_np, engram_pos=pos)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        m.engram.engram_conv_w = mx.random.normal(m.engram.engram_conv_w.shape) * 0.05
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        leak = float(mx.max(mx.abs(m(x1, use_checkpoint=False)[:, :20, :] - m(x2, use_checkpoint=False)[:, :20, :])).item())
        assert leak < 1e-5, f"{pos} causality leak: {leak}"

        vg_no = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
        vg_ck = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
        _, g_no = vg_no(m, x1)
        _, g_ck = vg_ck(m, x1)
        mx.eval(g_no, g_ck)
        gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
        print(f"\n  [M56 {pos}] causality={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert gdiff < 1e-4, f"{pos} ckpt grad parity failed: {gdiff}"


def test_3_m56_static_engine_cross_chunk_parity():
    mx.random.seed(302)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    x = mx.random.randint(0, v_sz, (1, 44), dtype=mx.int32)

    for pos in ("after_local1", "after_local0"):
        m = _make_toy_m56(v_sz, vb_np, engram_pos=pos)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        m.fg2_branch.fg2_gate_bk.bias = mx.full(m.fg2_branch.fg2_gate_bk.bias.shape, 1.3, dtype=mx.float32)
        m.engram.engram_conv_w = mx.random.normal(m.engram.engram_conv_w.shape) * 0.05
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        eng = StaticBReCDM6LM56Engine(m, global_cap=64)
        full = m(x, use_checkpoint=False)
        lp, st = eng.prefill(x[:, :20])
        md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
        argmax_ok = int(mx.argmax(lp[0, -1, :]).item()) == int(mx.argmax(full[0, 19, :]).item())
        for t in range(20, 44):
            lt = eng.decode_one(int(x[0, t].item()), st)
            md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
            argmax_ok = argmax_ok and (int(mx.argmax(lt).item()) == int(mx.argmax(full[0, t, :]).item()))
        print(f"\n  [M56 {pos}] StaticEngine 20->44 max_diff={md:.2e} | kv_kb={eng.live_kv_fp16_kb(44):.2f} | argmax_exact={argmax_ok}")
        assert md < 2e-4, f"{pos} StaticEngine parity failed: {md}"
        assert argmax_ok, f"{pos} StaticEngine greedy mismatch!"


def test_4_m56_compiled_amp_v2_convergence_and_liveness():
    mx.random.seed(303)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)

    for pos in ("after_local1", "after_local0"):
        m = _make_toy_m56(v_sz, vb_np, engram_pos=pos, seq_len=32)
        master = to_fp32(m.trainable_parameters())
        m.set_dtype(mx.bfloat16)
        m.update(to_bf16(master))
        mx.eval(master, m.parameters())

        init_snap = {k: mx.array(v) for k, v in tree_flatten(master)}
        opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
        opt.init(master)
        mx.eval(opt.state)

        vg = nn.value_and_grad(m, lambda mod, inp: mod.compute_loss(inp, lens_mx, include_mtp=True, use_checkpoint=True)[:2])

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
        for k in ("engram.engram_emb_table.weight", "engram.w_k.weight", "engram.w_v.weight", "engram.engram_conv_w", "fg2_branch.o_proj.weight", "fg2_branch.fg2_gate_bk.weight"):
            moved = float(mx.max(mx.abs(final_snap[k] - init_snap[k])).item())
            assert moved > 1e-5, f"{pos} parameter {k} stayed dead: {moved}"
        print(f"\n  [M56 {pos}] compiled AMP v2 BPBs={bpbs} | diag={m.diagnostic_metrics()}")
        assert bpbs[-1] < bpbs[0] - 0.3, f"{pos} failed to converge: {bpbs}"
