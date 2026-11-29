from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v12 import MorphLoopV12Config, MorphLoopV12Model, StaticV12Engine
from scripts.run_m26_v12 import build_v12_elastic_trainer


def _build_toy_tok():
    corpus = (
        "The history of science shows that experimental results matter.\n"
        "def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n    return compute_effective_embeddings(n-1)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_v12_budget_and_strict_causality_across_r2_r3_r4():
    print("\n=== M26 TEST 1: BReC-v12 Budget (~6.93M, Lean Active Core) & Strict 0.00e+00 Causality (R=2,3,4) ===")
    mx.random.seed(7)
    cfg = MorphLoopV12Config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopV12Model(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters(avg_loops=2.70)
    print(
        f"  Total={pc['total']/1e6:.2f}M | ActiveCore(avg R=2.7)={pc['active_core_avg']/1e6:.2f}M "
        f"| R=2:{pc['active_core_r2']/1e6:.2f}M | R=3:{pc['active_core_r3']/1e6:.2f}M | Adapters={pc['adapters']/1e3:.1f}K"
    )
    assert 6.7 <= pc["total"] / 1e6 <= 7.2 and pc["active_core_avg"] < 8.2e6

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    for r_m in (2, 3, 4):
        y1 = m(x1, n_loops_override=r_m, use_checkpoint=False)
        y2 = m(x2, n_loops_override=r_m, use_checkpoint=False)
        mx.eval(y1, y2)
        leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
        print(f"  [R={r_m}] causality_leak = {leak:.2e}")
        assert leak < 1e-5


def test_2_v12_checkpoint_grad_parity_and_new_param_grads():
    print("\n=== M26 TEST 2: BReC-v12 mx.checkpoint Grad Parity (<1e-4) + Non-Zero SSMax/Sink/LoRA/FiLM Grads ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV12Config(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn_outer=320, d_ffn_inner=160, id_rank=64, char_hidden=64, lora_rank=16, swa_window=8,
    )
    m = MorphLoopV12Model(cfg, vb)
    # Give q_lora_B and sink_v tiny random perturbation just for gradient-parity check across all branches
    m.rec.loop_global.q_lora_B = mx.random.normal(m.rec.loop_global.q_lora_B.shape) * 0.01
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.01
    mx.eval(m.parameters())

    xs = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    for r_m in (2, 3, 4):
        l_no, g_no = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, n_loops_override=r_m, use_checkpoint=False)[0])(m, xs)
        l_ck, g_ck = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, n_loops_override=r_m, use_checkpoint=True)[0])(m, xs)
        mx.eval(l_no, g_no, l_ck, g_ck)
        d_no, d_ck = dict(tree_flatten(g_no)), dict(tree_flatten(g_ck))
        max_gdiff = max(float(mx.max(mx.abs(d_no[k] - d_ck[k])).item()) for k in d_no)
        ss_g = float(mx.max(mx.abs(d_ck["rec.loop_global.ssmax_s"])).item())
        sk_g = float(mx.max(mx.abs(d_ck["rec.loop_global.sink_k"])).item())
        lb_g = float(mx.max(mx.abs(d_ck["rec.loop_global.q_lora_B"])).item())
        print(f"  [R={r_m}] ckpt_gdiff={max_gdiff:.2e} | ssmax_g={ss_g:.2e} | sink_k_g={sk_g:.2e} | lora_B_g={lb_g:.2e}")
        assert max_gdiff < 1e-4 and ss_g > 0.0 and sk_g > 0.0 and lb_g > 0.0


def test_3_static_v12_engine_exact_parity_for_r2_r3_r4():
    print("\n=== M26 TEST 3: StaticV12Engine Exact Parity (<1e-5) for Fused R=2, R=3, & R=4 Past Window ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV12Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn_outer=384, d_ffn_inner=256, id_rank=96, char_hidden=96, lora_rank=16, swa_window=8,
    )
    m = MorphLoopV12Model(cfg, vb)
    # Activate non-zero LoRA, FiLM, and Sink so every single new path is verified in decode parity!
    m.rec.loop_global.q_lora_B = mx.random.normal(m.rec.loop_global.q_lora_B.shape) * 0.02
    m.rec.loop_global.ffn_film_scale = mx.random.normal(m.rec.loop_global.ffn_film_scale.shape) * 0.05
    m.rec.loop_global.ffn_film_shift = mx.random.normal(m.rec.loop_global.ffn_film_shift.shape) * 0.02
    m.rec.loc_film_scale = mx.random.normal(m.rec.loc_film_scale.shape) * 0.05
    m.rec.loc_film_shift = mx.random.normal(m.rec.loc_film_shift.shape) * 0.02
    m.rec.loop_global.sink_v = mx.random.normal(m.rec.loop_global.sink_v.shape) * 0.05
    mx.eval(m.parameters())

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()

    for r_m in (2, 3, 4):
        full_l = m(x, e_eff=e_eff, n_loops_override=r_m, use_checkpoint=False)
        eng = StaticV12Engine(m, global_cap=32)
        l_pre, st = eng.prefill(x[:, :10], n_loops=r_m)
        parts = [l_pre[0]]
        for t in range(10, x.shape[1]):
            parts.append(eng.decode_one(int(ids[t]), st)[None, :])
        inc_l = mx.concatenate(parts, axis=0)[None, :, :]
        mx.eval(full_l, inc_l)
        err = float(mx.max(mx.abs(full_l - inc_l)).item())
        print(f"  [Fused R={r_m}, W=8, L=24] StaticV12Engine max_logit_diff = {err:.2e}")
        assert err < 1e-5


def test_4_elastic_3graph_compiled_muon_trains_cleanly():
    print("\n=== M26 TEST 4: Pre-Compiled 3-Graph Elastic Depth (R=2,3,4) Muon+AdamW Trains Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=16)
    cfg = MorphLoopV12Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn_outer=384, d_ffn_inner=256, id_rank=96, char_hidden=96, lora_rank=16, swa_window=16,
    )
    m = MorphLoopV12Model(cfg, vb)
    mx.eval(m.parameters())
    opt, grad_graphs, c_apply, flt = build_v12_elastic_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=12, warmup_steps=3
    )

    # Confirm ZERO embeddings or adapters leak into Muon
    bad = [k for k, v in tree_flatten(m.trainable_parameters()) if flt(k, v) and (max(v.shape) >= cfg.vocab_size or "emb" in k or "lora" in k)]
    assert not bad, f"Leaked into Muon: {bad}"

    ids = tok.encode("def compute_effective_embeddings(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    bpbs = []
    for r_step in (2, 3, 4, 2, 3, 4, 3, 2):
        l0, bp0, g0 = grad_graphs[r_step](x)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = grad_graphs[r_step](x)
        mx.eval(l1, bp1, g1)
        gn, lr_v = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_v)
        bpbs.append(round(float(bp0.item()), 3))

    lora_b_norm = float(mx.sqrt(mx.sum(m.rec.loop_global.q_lora_B ** 2)).item())
    print(f"  Elastic [2,3,4,2,3,4,3,2] BPBs={bpbs} | trained q_lora_B_norm={lora_b_norm:.4f}")
    assert bpbs[-1] < bpbs[0] - 0.5 and lora_b_norm > 0.0
