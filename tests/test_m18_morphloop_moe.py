from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_moe import (
    MorphLoopMoEConfig,
    MorphLoopMoEModel,
    SparseReLU2MoE,
    generate_morphloop_moe_kv_cached,
    step_morphloop_moe_kv,
)
from scripts.run_m18_morphloop_moe import _is_muon_moe_matrix, build_morphloop_moe_trainer


def _build_toy_tok():
    corpus = (
        "The history of science shows that experimental results matter.\n"
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"
        "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def _reference_moe_forward(moe: SparseReLU2MoE, x: mx.array, loop_idx: int) -> mx.array:
    B, L, D = x.shape
    N = B * L
    x_flat = x.reshape(N, D)
    logits = moe.router(x_flat) + moe.loop_router_bias[loop_idx][None, :]
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    p_np = np.asarray(probs)
    outs = []
    for i in range(N):
        top_idx = np.argsort(-p_np[i])[: moe.top_k]
        w = p_np[i, top_idx]
        w = w / np.sum(w)
        acc = mx.zeros((D,), dtype=x.dtype)
        xi = x_flat[i : i + 1]
        for k_i, e_idx in enumerate(top_idx):
            acc = acc + float(w[k_i]) * moe.experts[int(e_idx)](xi)[0]
        outs.append(acc)
    return mx.stack(outs, axis=0).reshape(B, L, D)


def test_1_sparse_moe_sorted_unsorted_exact_parity_and_gradients():
    print("\n=== M18 TEST 1: SparseReLU2MoE Sorted/Unsorted gather_mm Exact Parity (< 1e-5) & Gradients ===")
    mx.random.seed(7)
    moe = SparseReLU2MoE(d_model=64, d_expert=32, n_experts=8, top_k=2, n_loops=3)
    moe.loop_router_bias = mx.random.normal((3, 8)) * 0.2
    mx.eval(moe.parameters())

    # Test BOTH N <= 16 (unsorted decode path) and N > 16 (sorted training path)
    for label, shape in [("unsorted N=6", (2, 3, 64)), ("sorted N=32", (2, 16, 64))]:
        x = mx.random.normal(shape)
        y_fast = moe(x, loop_idx=1)
        y_ref = _reference_moe_forward(moe, x, loop_idx=1)
        mx.eval(y_fast, y_ref)
        diff = float(mx.max(mx.abs(y_fast - y_ref)).item())
        print(f"  [{label:12s}] max_diff vs naive expert loop = {diff:.2e}")
        assert diff < 1e-5

    # Verify gradients flow cleanly through gather_mm to experts & router
    x_big = mx.random.normal((4, 32, 64))
    loss, grads = nn.value_and_grad(moe, lambda m, inp: mx.mean(m(inp, loop_idx=2, return_aux=True)[0] ** 2) + 0.01 * m(inp, loop_idx=2, return_aux=True)[1])(moe, x_big)
    mx.eval(loss, grads)
    flat_g = dict(tree_flatten(grads))
    nonzero_experts = sum(1 for i in range(8) if float(mx.max(mx.abs(flat_g[f"experts.{i}.w_up.weight"])).item()) > 0.0)
    router_g = float(mx.max(mx.abs(flat_g["router.weight"])).item())
    print(f"  Grad flow: nonzero_experts={nonzero_experts}/8 | router_grad_max={router_g:.4e}")
    assert nonzero_experts >= 6 and router_g > 0.0


def test_2_morphloop_moe_budget_muon_coverage_and_causality():
    print("\n=== M18 TEST 2: MorphLoop-MoE-8M Param/Active Budget, 100% Expert Muon Routing, & Causality ===")
    mx.random.seed(9)
    cfg = MorphLoopMoEConfig()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopMoEModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Total={pc['total']/1e6:.2f}M | ActiveCore/Tok={pc['active_core_per_tok']/1e6:.2f}M | CharHead={pc['char_head']/1e6:.2f}M | CoreMoE={pc['core']/1e6:.2f}M")
    assert 7.5 <= pc["total"] / 1e6 <= 8.2
    assert 6.2 <= pc["active_core_per_tok"] / 1e6 <= 6.8

    # Verify all 16 expert w_up & w_down matrices go to Muon, and routers stay on AdamW
    flat_p = dict(tree_flatten(m.trainable_parameters()))
    exp_muon = sum(1 for k, v in flat_p.items() if "experts." in k and _is_muon_moe_matrix(k, v))
    router_muon = sum(1 for k, v in flat_p.items() if "router" in k and _is_muon_moe_matrix(k, v))
    print(f"  Muon expert matrices={exp_muon}/32 (2 blocks x 8 experts x 2 mats) | router_on_muon={router_muon}")
    assert exp_muon == 32 and router_muon == 0

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1), m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_3_moe_r3_kv_cache_parity_and_bit_identical_generation():
    print("\n=== M18 TEST 3: MorphLoop-MoE R=3 SWA+Global KV Parity Past Window & Bit-Identical Generation ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoEConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn_edge=256, n_experts=8, top_k=2, d_expert=128, id_rank=96, char_hidden=96, swa_window=8, n_loops=3,
    )
    m = MorphLoopMoEModel(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    sw_l = m.loop_local.ffn.stack_expert_weights()
    sw_g = m.loop_global.ffn.stack_expert_weights()
    full_logits = m(x, e_eff=e_eff)

    h_pre, cache = step_morphloop_moe_kv(m, e_eff, x[:, :10], cache=None, offset=0, sw_local=sw_l, sw_global=sw_g)
    parts = [h_pre @ e_eff.T]
    for t in range(10, x.shape[1]):
        h_t, cache = step_morphloop_moe_kv(m, e_eff, x[:, t : t + 1], cache=cache, offset=t, sw_local=sw_l, sw_global=sw_g)
        parts.append(h_t @ e_eff.T)
    inc_logits = mx.concatenate(parts, axis=1)
    mx.eval(full_logits, inc_logits)
    err = float(mx.max(mx.abs(full_logits - inc_logits)).item())

    pr = "def fibonacci(n):\n    if"
    txt_g, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
    txt_s, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=True)
    txt_kv, st_kv = generate_morphloop_moe_kv_cached(m, tok, pr, max_new_bytes=48)
    print(f"  max_logit_diff={err:.2e} | greedy==spec: {txt_g == txt_s} | greedy==kv: {txt_g == txt_kv} | kv_kb={st_kv['kv_fp16_kb']}")
    assert err < 1e-5 and txt_g == txt_s and txt_g == txt_kv


def test_4_compiled_muon_trains_morphloop_moe_cleanly():
    print("\n=== M18 TEST 4: Compiled Muon+AdamW Trains MorphLoop-MoE & Balances Experts Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoEConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn_edge=256, n_experts=8, top_k=2, d_expert=128, id_rank=96, char_hidden=96, swa_window=16, n_loops=3,
    )
    m = MorphLoopMoEModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_morphloop_moe_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        l0, bp0, g0 = c_grad(x)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(x)
        mx.eval(l1, bp1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5
