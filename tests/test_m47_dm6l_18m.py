"""Pre-flight verification tests for Milestone 47 (Flagship BReC-DM6L-18M + mix_500mb)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.brec_dm6l_18m import build_dm6l_18m_engine, build_dm6l_18m_model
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


def test_1_dm6l_18m_budget_0dim_partition_and_kv_footprint():
    vb = np.zeros((8192, 16), dtype=np.int32)
    model, cfg = build_dm6l_18m_model(vb, seq_len=736)
    assert_no_zero_dim_params(model)
    part = summarize_optimizer_partition(model.trainable_parameters(), cfg.vocab_size)
    eng = build_dm6l_18m_engine(model, global_cap=4096)
    kv_8k = eng.live_kv_fp16_kb(1808)
    print(
        f"\n  [BReC-DM6L-18M] total={part['total']/1e6:.2f}M (NM={part['normuon']/1e6:.2f}M | "
        f"awd={part['adam_wd']/1e6:.2f}M | nowd={part['adam_nowd']}) | 8K_KV={kv_8k:.1f} KB"
    )
    assert 18.2e6 <= part["total"] <= 19.2e6, f"Unexpected 18M budget: {part['total']}"
    assert kv_8k < 2500.0, f"Expected 8K KV < 2500 KB, got {kv_8k}"
    for k in ("char_alpha", "global_2.ssmax_s", "global_4.ssmax_s", "sink_k", "sink_v", "core_norm.weight", "fg2_branch.norm.weight"):
        assert k in part["nowd_keys"], f"{k} MUST be in wd=0.0 group!"


def test_2_dm6l_18m_gqa_and_fg2_6head_static_engine_parity():
    mx.random.seed(81)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    # Exact 8h/4kv GQA + 6-head FG2 topology at reduced width for fast parity test
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=256, n_heads=8, n_kv_heads=4, d_ffn=512, swa_window=16, seq_len=64,
    )
    model = BReCDM6LModel(cfg, vb_np, fg2_heads=6, fg2_d_head=32, fg2_chunk_size=32)
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    for blk in (model.local_0, model.local_1, model.local_3, model.local_5, model.global_2, model.global_4):
        blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
        blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
    mx.eval(model.parameters())

    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)
    leak = float(mx.max(mx.abs(model(x1, use_checkpoint=False)[:, :20, :] - model(x2, use_checkpoint=False)[:, :20, :])).item())
    assert leak < 1e-5, f"Causality leak: {leak}"

    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"Ckpt grad parity failed: {gdiff}"

    eng = StaticBReCDM6LEngine(model, global_cap=64)
    full = model(x1, use_checkpoint=False)
    lp, st = eng.prefill(x1[:, :20])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
    for t in range(20, 40):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [DM6L-18M topology causality={leak:.2e} | ckpt_gdiff={gdiff:.2e} | cross-chunk 20->40 diff={md:.2e}] PASSED")
    assert md < 1e-4, f"StaticBReCDM6LEngine parity failed: {md}"


def test_3_dm6l_18m_full_scale_amp_v2_ram_and_step():
    mx.random.seed(83)
    mx.clear_cache()
    mx.reset_peak_memory()
    vb = np.full((8192, 16), 256, dtype=np.int32)
    vb[:, 0] = 65
    lens_mx = mx.ones((8192,), dtype=mx.int32) * 3

    model, cfg = build_dm6l_18m_model(vb, seq_len=736)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, peak_lr=1.8e-3, adam_lr=1.1e-3, total_steps=10, warmup_steps=2)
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

    x = mx.random.randint(0, 8192, (8, 736), dtype=mx.int32)
    bpbs = []
    for _ in range(3):
        loss, bpb, g = c_grad(x)
        mx.eval(loss, bpb, g)
        master = c_apply(master, to_fp32(g))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(f"\n  [Full 18.67M AMP v2 B=8 L=736] Peak RAM={peak_gb:.2f} GB | BPBs={bpbs}")
    assert peak_gb < 3.5, f"18M Peak RAM too high: {peak_gb:.2f} GB"
    assert bpbs[-1] < bpbs[0], f"18M failed to decrease loss: {bpbs}"


def test_4_mix_500mb_shards_present():
    p500 = Path("data/mix_500mb/mc8k_v3/train.u16.bin")
    p250_ve = Path("data/mix_250mb/mc8k_v3/val_edu.u16.bin")
    p250_vc = Path("data/mix_250mb/mc8k_v3/val_code.u16.bin")
    assert p500.exists() and p500.stat().st_size > 300_000_000, f"Missing/small 500mb shard: {p500}"
    assert p250_ve.exists() and p250_vc.exists(), "Missing held-out val shards in data/mix_250mb/mc8k_v3"
