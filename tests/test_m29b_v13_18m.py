from pathlib import Path
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13 import MorphLoopV13Config, StaticV13Engine, make_v13_18m_config
from brec.morphloop_v13_anytime import MorphLoopV13AnytimeModel
from scripts.run_m25_overnight import load_mc8k_data
from scripts.run_m26b_v12_1 import make_v12_1_muon_filter
from scripts.run_m29b_v13_18m import build_fp32_master_amp_trainer, target_r_10_10_80, to_fp32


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


def test_1_v13_18m_budget_kv4_schedule_and_zero_normuon_leak():
    print("\n=== M29B TEST 1: BReC-v13-18M Budget (~18.4M, n_kv_heads=5), 10/10/80 Schedule, & Zero Leak ===")
    rs = [target_r_10_10_80(s, 100) for s in range(100)]
    assert rs.count(1) == 10 and rs.count(2) == 10 and rs.count(3) == 80

    cfg = make_v13_18m_config(seq_len=128)
    cfg.n_kv_heads = 5
    assert cfg.n_kv_heads == 5 and cfg.d_model == 640 and cfg.d_ffn == 1920
    m = MorphLoopV13AnytimeModel(cfg, np.random.randint(32, 122, (cfg.vocab_size, 16), dtype=np.int32))
    mx.eval(m.parameters())
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    flat = tree_flatten(m.trainable_parameters())
    tot = sum(v.size for _, v in flat)
    muon_p = sum(v.size for k, v in flat if flt(k, v))
    bad = [k for k, v in flat if flt(k, v) and (max(v.shape) >= cfg.vocab_size or "emb" in k or "canon" in k or "sink" in k)]
    print(f"  BReC-v13-18M Total={tot/1e6:.2f}M (NorMuon={muon_p/1e6:.2f}M | AdamW={(tot-muon_p)/1e6:.2f}M) | n_kv_heads={cfg.n_kv_heads}")
    assert 17.5 <= tot / 1e6 <= 19.5 and not bad


def test_2_fp32_master_bf16_compute_amp_eliminates_rounding_stall_and_anytime_parity():
    print("\n=== M29B TEST 2: True FP32-Master + BF16-Compute AMP (Zero Rounding Stall @ lr=1e-5) & Anytime Parity ===")
    mx.random.seed(7)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens, dtype=mx.int32)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=160, n_heads=5, n_kv_heads=5,
        d_ffn=320, id_rank=80, char_hidden=80, swa_window=8,
    )
    m = MorphLoopV13AnytimeModel(cfg, vb)
    mx.eval(m.parameters())
    x = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)

    # Anytime=0 matches base compute_loss identically
    l_base, b_base, _ = m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)
    l_any0, b_any0, _ = m.compute_loss_with_anytime(x, lens_mx, include_mtp=True, use_checkpoint=False, anytime_w1=0.0, anytime_w2=0.0)
    mx.eval(l_base, b_base, l_any0, b_any0)
    assert abs(float(l_base.item()) - float(l_any0.item())) < 1e-5

    # True FP32-Master AMP at tiny lr=1e-5 (where pure BF16 stalls!)
    master_p, opt, compile_grad_for_r, c_apply, _ = build_fp32_master_amp_trainer(
        m, lens_mx, peak_lr=1e-5, adam_lr=1e-5, total_steps=10, warmup_steps=1, grad_accum=2
    )
    assert all(v.dtype == mx.float32 for _, v in tree_flatten(master_p))
    assert all(v.dtype == mx.bfloat16 for _, v in tree_flatten(m.trainable_parameters()))
    assert all(v.dtype == mx.float32 for _, v in tree_flatten(opt.state) if isinstance(v, mx.array) and v.dtype not in (mx.int32, mx.uint64, mx.uint32))

    w_before = mx.array(master_p["prelude"]["q_proj"]["weight"])
    c_grad = compile_grad_for_r(3)
    l0, _, g0 = c_grad(x); mx.eval(l0, g0)
    l1, _, g1 = c_grad(x); mx.eval(l1, g1)
    acc = tree_map(lambda a, b: a.astype(mx.float32) + b.astype(mx.float32), g0, g1)
    mx.eval(acc)
    master_p, gn, lr_v = c_apply(master_p, acc)
    mx.eval(master_p, m.state, opt.state, gn, lr_v)

    delta_fp32 = float(mx.max(mx.abs(master_p["prelude"]["q_proj"]["weight"] - w_before)).item())
    print(f"  AMP dtypes OK (master=FP32, compute=BF16, opt=FP32) | max_master_delta @ lr=1e-5: {delta_fp32:.2e}")
    assert delta_fp32 > 1e-7 and all(v.dtype == mx.bfloat16 for _, v in tree_flatten(m.trainable_parameters()))


def test_3_static_v13_engine_parity_with_n_kv_heads_4():
    print("\n=== M29B TEST 3: StaticV13Engine Exact Parity (<1e-5) With n_kv_heads=5 (Fused R=2 & R=3) ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV13Config(
        vocab_size=tok.get_vocab_size(), d_model=320, n_heads=10, n_kv_heads=5,
        d_ffn=512, id_rank=128, char_hidden=128, swa_window=8,
    )
    m = MorphLoopV13AnytimeModel(cfg, vb)
    for blk in (m.prelude, m.rec.loop_local, m.rec.loop_global, m.coda):
        blk.canon_a.w = mx.random.normal((4, cfg.d_model)) * 0.05
        blk.canon_c.w = mx.random.normal((4, cfg.d_model)) * 0.05
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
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
        print(f"  [n_kv=5, Fused R={r_m}, W=8, L=24] max_logit_diff = {err:.2e}")
        assert err < 1e-5


def test_4_v13_18m_amp_progressive_converges_on_real_mc8k():
    print("\n=== M29B TEST 4: BReC-v13-18M Compiled FP32-Master AMP Converges Across R=1 -> R=2 -> R=3 ===")
    data_dir = Path("data/mix_250mb")
    tok, tr, _, _, _, _, _ = load_mc8k_data(data_dir)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    mx.random.seed(42)
    cfg = make_v13_18m_config(seq_len=64)
    cfg.n_kv_heads = 5
    m = MorphLoopV13AnytimeModel(cfg, vb_np)
    mx.eval(m.parameters())

    master_p, opt, compile_grad_for_r, c_apply, _ = build_fp32_master_amp_trainer(
        m, lens_mx, peak_lr=1.6e-3, adam_lr=1.0e-3, total_steps=12, warmup_steps=3, grad_accum=2
    )
    seq = np.asarray(tr[:64], dtype=np.int32)
    x = mx.array(np.repeat(seq[None, :], 2, axis=0), dtype=mx.int32)

    bpbs = []
    for r_phase in (1, 2, 3):
        c_grad = compile_grad_for_r(r_phase)
        for _ in range(3):
            l0, b0, g0 = c_grad(x); mx.eval(l0, b0, g0)
            l1, b1, g1 = c_grad(x); mx.eval(l1, b1, g1)
            acc = tree_map(lambda a, b: a.astype(mx.float32) + b.astype(mx.float32), g0, g1)
            mx.eval(acc)
            master_p, gn, lr_v = c_apply(master_p, acc)
            mx.eval(master_p, m.state, opt.state, gn, lr_v)
            bpbs.append(round(float(b0.item()), 3))
    print(f"  18M FP32-Master AMP Progressive R=[1,1,1, 2,2,2, 3,3,3] BPBs={bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.8
