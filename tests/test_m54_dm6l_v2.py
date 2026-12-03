"""Pre-flight verification tests for Milestone 54 (Delta-AttnRes, FG2-GDN2-Neg, Engram-Lite)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, make_v2_optimizer_filters, summarize_optimizer_partition
from brec.brec_dm6l_m54 import (
    BReCDM6LM54Model,
    FG2GDN2NegBranch,
    StaticBReCDM6LM54Engine,
    build_m54_model,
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


def _make_toy_variant(job_key: str, v_sz: int, vb_np: np.ndarray, seq_len: int = 64) -> BReCDM6LM54Model:
    cfg = FairHybridConfig(
        vocab_size=v_sz,
        max_token_bytes=16,
        d_char=16,
        char_hidden=64,
        id_rank=64,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        d_ffn=192 if job_key == "dm6l_v2_engram" else 256,
        swa_window=16,
        seq_len=seq_len,
    )
    return BReCDM6LM54Model(
        cfg,
        vb_np,
        fg2_heads=2,
        fg2_d_head=16,
        fg2_chunk_size=32,
        use_delta_attnres=(job_key == "dm6l_v2_dar"),
        use_gdn2_neg=(job_key == "dm6l_v2_gdn2"),
        use_engram_lite=(job_key == "dm6l_v2_engram"),
        engram_bigram_sizes=(521, 509, 503, 499),
        engram_trigram_sizes=(1031, 1021, 1019, 1013),
    )


def test_1_zero_dim_and_optimizer_partition():
    vb = np.zeros((8192, 16), dtype=np.int32)
    is_nm, is_awd = make_v2_optimizer_filters(8192)

    for key in ("dm6l_v2_dar", "dm6l_v2_gdn2", "dm6l_v2_engram"):
        m, _ = build_m54_model(key, seq_len=736, vocab_bytes_np=vb)
        assert_no_zero_dim_params(m)
        part = summarize_optimizer_partition(m.trainable_parameters(), 8192)
        print(
            f"\n  [{key}] Total={part['total']/1e6:.2f}M | NorMuon={part['normuon']/1e6:.2f}M | "
            f"AdamWD={part['adam_wd']/1e6:.2f}M | AdamNoWD={part['adam_nowd']}"
        )

        flat = dict(tree_flatten(m.trainable_parameters()))
        if key == "dm6l_v2_dar":
            assert 9.10e6 <= part["total"] <= 9.35e6
            for i in range(12):
                assert f"dar_routers.{i}.query" in part["nowd_keys"]
                assert f"dar_routers.{i}.gate_scale" in part["nowd_keys"]
                assert f"dar_routers.{i}.norm.weight" in part["nowd_keys"]
        elif key == "dm6l_v2_gdn2":
            assert 9.20e6 <= part["total"] <= 9.50e6
            for k in ("fg2_branch.fg2_gate_bk.bias", "fg2_branch.fg2_gate_bv.bias", "fg2_branch.fg2_gate_alpha.bias"):
                assert k in part["nowd_keys"], f"{k} must be in AdamNoWD!"
            for k in ("fg2_branch.fg2_gate_bk.weight", "fg2_branch.fg2_gate_bv.weight"):
                assert is_awd(k, flat[k]) and not is_nm(k, flat[k]), f"{k} must be in AdamWD!"
        elif key == "dm6l_v2_engram":
            assert 12.2e6 <= part["total"] <= 13.5e6
            engram_nm = sum(v.size for k, v in flat.items() if "engram_emb_tables" in k and is_nm(k, v))
            engram_wd = sum(v.size for k, v in flat.items() if "engram_emb_tables" in k and is_awd(k, v))
            assert engram_nm == 0, f"Engram tables leaked into NorMuon: {engram_nm}"
            assert engram_wd > 4.5e6, f"Expected >4.5M Engram table params in AdamWD, got {engram_wd}"
            assert is_awd("engram.engram_conv_w", flat["engram.engram_conv_w"])


def test_2_gdn2_neg_chunked_vs_recurrent_exact_parity():
    mx.random.seed(101)
    branch = FG2GDN2NegBranch(d_model=64, n_heads=2, d_head=16, chunk_size=32)
    # Push bk bias positive (+1.5 -> 2*sigmoid(1.5) ~= 1.635) to explicitly stress negative eigenvalues (>1.0)
    branch.fg2_gate_bk.bias = mx.full(branch.fg2_gate_bk.bias.shape, 1.5, dtype=mx.float32)
    branch.fg2_gate_bv.bias = mx.full(branch.fg2_gate_bv.bias.shape, 0.2, dtype=mx.float32)
    branch.o_proj.weight = mx.random.normal(branch.o_proj.weight.shape) * 0.08
    mx.eval(branch.parameters())

    T = 96  # 3 full C=32 chunks
    x = mx.random.normal((1, T, 64), dtype=mx.float32)
    y_chunk, s_chunk = branch.forward_with_state(x)

    S = mx.zeros((1, 2, 16, 16), dtype=mx.float32)
    ys = []
    for t in range(T):
        yt, S = branch.step_one(x[:, t : t + 1, :], S)
        ys.append(yt)
    y_rec = mx.concatenate(ys, axis=1)
    mx.eval(y_chunk, y_rec, s_chunk, S)

    y_diff = float(mx.max(mx.abs(y_chunk - y_rec)).item())
    s_diff = float(mx.max(mx.abs(s_chunk - S)).item())
    print(f"\n  [GDN2-Neg T=96 neg-eig stress] out_diff={y_diff:.2e} | state_diff={s_diff:.2e}")
    assert y_diff < 1e-4, f"GDN2-Neg chunk vs recurrent output mismatch: {y_diff}"
    assert s_diff < 1e-4, f"GDN2-Neg chunk vs recurrent state mismatch: {s_diff}"


def test_3_strict_causality_and_ckpt_parity_all_variants():
    mx.random.seed(102)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)

    for key in ("dm6l_v2_dar", "dm6l_v2_gdn2", "dm6l_v2_engram"):
        m = _make_toy_variant(key, v_sz, vb_np)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if m.use_engram_lite:
            m.engram.engram_conv_w = mx.random.normal(m.engram.engram_conv_w.shape) * 0.05
        if m.use_delta_attnres:
            for r in m.dar_routers:
                r.query = mx.random.normal(r.query.shape) * 0.1
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        leak = float(mx.max(mx.abs(m(x1, use_checkpoint=False)[:, :20, :] - m(x2, use_checkpoint=False)[:, :20, :])).item())
        assert leak < 1e-5, f"{key} causality leak: {leak}"

        vg_no = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
        vg_ck = nn.value_and_grad(m, lambda mod, x: mod.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
        _, g_no = vg_no(m, x1)
        _, g_ck = vg_ck(m, x1)
        mx.eval(g_no, g_ck)
        gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
        print(f"\n  [{key}] causality={leak:.2e} | ckpt_gdiff={gdiff:.2e}")
        assert gdiff < 1e-4, f"{key} ckpt grad parity failed: {gdiff}"


def test_4_static_engine_prefill_decode_parity_all_variants():
    mx.random.seed(103)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    x = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)

    for key in ("dm6l_v2_dar", "dm6l_v2_gdn2", "dm6l_v2_engram"):
        m = _make_toy_variant(key, v_sz, vb_np)
        m.fg2_branch.o_proj.weight = mx.random.normal(m.fg2_branch.o_proj.weight.shape) * 0.05
        if m.use_gdn2_neg:
            m.fg2_branch.fg2_gate_bk.bias = mx.full(m.fg2_branch.fg2_gate_bk.bias.shape, 1.2, dtype=mx.float32)
        if m.use_engram_lite:
            m.engram.engram_conv_w = mx.random.normal(m.engram.engram_conv_w.shape) * 0.05
        if m.use_delta_attnres:
            for r in m.dar_routers:
                r.query = mx.random.normal(r.query.shape) * 0.1
        for blk in (m.local_0, m.local_1, m.local_3, m.local_5, m.global_2, m.global_4):
            blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
            blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
        mx.eval(m.parameters())

        eng = StaticBReCDM6LM54Engine(m, global_cap=64)
        full = m(x, use_checkpoint=False)
        lp, st = eng.prefill(x[:, :20])
        md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
        argmax_ok = int(mx.argmax(lp[0, -1, :]).item()) == int(mx.argmax(full[0, 19, :]).item())
        for t in range(20, 40):
            lt = eng.decode_one(int(x[0, t].item()), st)
            md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
            argmax_ok = argmax_ok and (int(mx.argmax(lt).item()) == int(mx.argmax(full[0, t, :]).item()))
        print(f"\n  [{key}] prefill+decode 20->40 max_diff={md:.2e} | kv_kb={eng.live_kv_fp16_kb(40):.2f} | argmax_exact={argmax_ok}")
        assert md < 2e-4, f"{key} StaticEngine parity failed: {md}"
        assert argmax_ok, f"{key} StaticEngine greedy token mismatch!"


def test_5_compiled_amp_v2_step_and_grad_liveness():
    mx.random.seed(104)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    x = mx.random.randint(0, v_sz, (2, 32), dtype=mx.int32)

    for key in ("dm6l_v2_dar", "dm6l_v2_gdn2", "dm6l_v2_engram"):
        m = _make_toy_variant(key, v_sz, vb_np, seq_len=32)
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

        def _moved(k_name: str) -> float:
            return float(mx.max(mx.abs(final_snap[k_name] - init_snap[k_name])).item())

        if key == "dm6l_v2_dar":
            assert _moved("dar_routers.5.query") > 1e-4
            assert _moved("dar_routers.5.gate_scale") > 1e-4
        elif key == "dm6l_v2_gdn2":
            assert _moved("fg2_branch.o_proj.weight") > 1e-4
            assert _moved("fg2_branch.fg2_gate_bk.weight") > 1e-5
            assert _moved("fg2_branch.fg2_gate_bv.weight") > 1e-5
        elif key == "dm6l_v2_engram":
            assert _moved("engram.engram_emb_tables.0.weight") > 1e-4
            assert _moved("engram.w_k.weight") > 1e-4
            assert _moved("engram.w_v.weight") > 1e-4
            assert _moved("engram.engram_conv_w") > 1e-4

        print(f"\n  [{key}] compiled AMP v2 BPBs={bpbs} | diag={m.diagnostic_metrics()}")
        assert bpbs[-1] < bpbs[0] - 0.3, f"{key} failed to converge: {bpbs}"
