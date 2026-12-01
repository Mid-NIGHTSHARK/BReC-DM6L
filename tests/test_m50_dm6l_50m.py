"""Pre-flight verification tests for Milestone 50 (Flagship BReC-DM6L-50M + data/mix_1500mb + mc16k_v1)."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l import BReCDM6LModel, StaticBReCDM6LEngine
from brec.brec_dm6l_50m import build_dm6l_50m_engine, build_dm6l_50m_model
from brec.fair_hybrid import FairHybridConfig
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def test_1_mix_1500mb_disjoint_and_mc16k_ready():
    root = Path("data/mix_1500mb")
    cdir = root / "mc16k_v1"
    meta_p = cdir / "meta.json"
    assert meta_p.exists(), f"Missing {meta_p}"
    meta = json.loads(meta_p.read_text())
    assert meta["vocab_size"] == 16384
    assert (cdir / "train.u16.bin").stat().st_size > 800_000_000
    assert (cdir / "val_code.u16.bin").exists() and (cdir / "val_edu.u16.bin").exists()
    assert (root / "eval_algo_id_clean_1500m.json").exists()
    assert meta["algo_clean_1500m"]["clean_leaks"] == 0
    if "stream_meta" in meta and meta["stream_meta"]:
        assert meta["stream_meta"]["edu"]["val_prefix_sha256_match"] is True
        assert meta["stream_meta"]["code"]["val_prefix_sha256_match"] is True
    tok = Tokenizer.from_file(str(cdir / "morphchar_16384.json"))
    # Confirm digit-atomic tokenization on 16k vocab
    ids_add = tok.encode("ADD 4829 + 7395 = 12224").ids
    toks_add = [tok.id_to_token(i) for i in ids_add]
    print(f"\n  [mc16k_v1] bpt_train={meta['train']['bpt']:.4f} | bpt_code={meta['val_code']['bpt']:.4f} | ADD tokens={toks_add}")
    for d in "4829":
        assert any(d in t and len(t.strip()) <= 2 for t in toks_add), f"Digit {d} not atomic in {toks_add}"


def test_2_dm6l_50m_budget_0dim_partition_and_kv():
    vb = np.zeros((16384, 16), dtype=np.int32)
    model, cfg = build_dm6l_50m_model(vb, seq_len=672, vocab_size=16384, use_checkpoint=False)
    assert_no_zero_dim_params(model)
    part = summarize_optimizer_partition(model.trainable_parameters(), cfg.vocab_size)
    eng = build_dm6l_50m_engine(model, global_cap=2048)
    kv_8k = eng.live_kv_fp16_kb(1808)
    print(
        f"\n  [BReC-DM6L-50M] total={part['total']/1e6:.2f}M (NM={part['normuon']/1e6:.2f}M | "
        f"awd={part['adam_wd']/1e6:.2f}M | nowd={part['adam_nowd']}) | 8K_KV={kv_8k:.0f} KB"
    )
    assert 49.0e6 <= part["total"] <= 52.0e6
    assert kv_8k < 2600.0
    for k in ("char_alpha", "global_2.ssmax_s", "global_4.ssmax_s", "sink_k", "sink_v", "core_norm.weight", "fg2_branch.norm.weight"):
        assert k in part["nowd_keys"], f"{k} MUST be in wd=0.0 group!"


def test_3_dm6l_50m_12h_4kv_fg2_8head_causality_and_static_engine_parity():
    mx.random.seed(501)
    # Exact 12h/4kv GQA + 8-head FG2 topology at reduced width for fast exact parity verification
    v_sz = 512
    vb_np = np.full((v_sz, 16), 256, dtype=np.int32)
    vb_np[:, 0] = 65
    cfg = FairHybridConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=384, n_heads=12, n_kv_heads=4, d_ffn=768, swa_window=16, seq_len=64, use_checkpoint=False,
    )
    model = BReCDM6LModel(cfg, vb_np, fg2_heads=8, fg2_d_head=32, fg2_chunk_size=32)
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    for blk in (model.local_0, model.local_1, model.local_3, model.local_5, model.global_2, model.global_4):
        blk.canon_a.w = mx.random.normal(blk.canon_a.w.shape) * 0.05
        blk.canon_c.w = mx.random.normal(blk.canon_c.w.shape) * 0.05
    mx.eval(model.parameters())

    x1 = mx.random.randint(0, v_sz, (1, 40), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :20], (x1[:, 20:] + 1) % v_sz], axis=1)
    leak = float(mx.max(mx.abs(model(x1, use_checkpoint=False)[:, :20, :] - model(x2, use_checkpoint=False)[:, :20, :])).item())
    assert leak < 1e-5, f"Causality leak: {leak}"

    eng = StaticBReCDM6LEngine(model, global_cap=64)
    full = model(x1, use_checkpoint=False)
    lp, st = eng.prefill(x1[:, :20])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, 19, :])).item())
    for t in range(20, 40):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [DM6L-50M 12h/4kv+FG2-8h causality={leak:.2e} | cross-chunk 20->40 diff={md:.2e}] PASSED")
    assert md < 1e-4


def test_4_dm6l_50m_full_scale_amp_v2_ram_and_convergence():
    mx.random.seed(503)
    mx.clear_cache()
    mx.reset_peak_memory()
    tok = Tokenizer.from_file("data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model, cfg = build_dm6l_50m_model(vb_np, seq_len=672, vocab_size=16384, use_checkpoint=False)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(cfg.vocab_size, peak_lr=1.6e-3, adam_lr=1.0e-3, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2])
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

    x = mx.random.randint(0, 16384, (8, 672), dtype=mx.int32)
    bpbs = []
    for _ in range(3):
        loss, bpb, g = c_grad(x)
        mx.eval(loss, bpb, g)
        master = c_apply(master, to_fp32(g))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(f"\n  [Full 50.61M AMP v2 no_ckpt B=8 L=672] Peak RAM={peak_gb:.2f} GB | BPBs={bpbs}")
    assert peak_gb < 4.8, f"50M Peak RAM too high: {peak_gb:.2f} GB"
    assert bpbs[-1] < bpbs[0], f"50M failed to decrease loss: {bpbs}"
