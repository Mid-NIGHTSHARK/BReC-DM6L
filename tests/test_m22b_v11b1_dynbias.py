from pathlib import Path
import tempfile

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v11b_mor import MorphLoopMoRConfig, MorphLoopMoRModel
from scripts.run_m22_v11b_mor import build_mor_trainer
from scripts.run_m22b_v11b1_mor_dynbias import update_dynamic_router_biases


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


def test_1_dynamic_bias_recovers_from_total_collapse():
    print("\n=== M22B TEST 1: Loss-Free Dynamic Bias Recovers Automatically From Forced 0% Router Collapse ===")
    mx.random.seed(7)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_kv_heads=2,
        d_ffn=256, id_rank=64, char_hidden=64, swa_window=16, budget_loss_w=0.0, use_checkpoint=False,
    )
    m = MorphLoopMoRModel(cfg, vb)
    # Force total collapse (bias = -1.5 => 0% routed)
    m.router1.bias = mx.array([-1.5], dtype=mx.float32)
    m.router2.bias = mx.array([-1.5], dtype=mx.float32)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)
    lens_mx = mx.array(lens, dtype=mx.int32)

    _, _, _, f2_0, f3_0 = m.compute_loss(x, lens_mx, include_mtp=False)
    mx.eval(f2_0, f3_0)
    for _ in range(45):
        _, _, _, f2, f3 = m.compute_loss(x, lens_mx, include_mtp=False)
        mx.eval(f2, f3)
        update_dynamic_router_biases(m, float(f2.item()), float(f3.item()), 0.50, 0.25, gain=0.4, max_step=0.08)

    _, _, _, f2_end, f3_end = m.compute_loss(x, lens_mx, include_mtp=False)
    mx.eval(f2_end, f3_end)
    print(f"  Start: R2={float(f2_0.item())*100:.1f}% R3={float(f3_0.item())*100:.1f}% -> Recovered: R2={float(f2_end.item())*100:.1f}% R3={float(f3_end.item())*100:.1f}%")
    assert float(f2_0.item()) < 0.05 and float(f2_end.item()) > 0.35 and float(f3_end.item()) > 0.15


def test_2_compiled_muon_with_dynamic_bias_trains_cleanly():
    print("\n=== M22B TEST 2: Compiled Muon+AdamW + Dynamic Bias Update Runs Cleanly ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopMoRConfig(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, budget_loss_w=0.0, use_checkpoint=True,
    )
    m = MorphLoopMoRModel(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_mor_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    bpbs = []
    for _ in range(6):
        l0, bp0, f20, f30, g0 = c_grad(x)
        mx.eval(l0, bp0, f20, f30, g0)
        l1, bp1, f21, f31, g1 = c_grad(x)
        mx.eval(l1, bp1, f21, f31, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        update_dynamic_router_biases(m, 0.5 * (float(f20.item()) + float(f21.item())), 0.5 * (float(f30.item()) + float(f31.item())), 0.50, 0.25)
        bpbs.append(float(bp0.item()))

    print(f"  BPBs={[round(v, 3) for v in bpbs]} | biases=({float(m.router1.bias.item()):+.3f}, {float(m.router2.bias.item()):+.3f})")
    assert bpbs[-1] < bpbs[0] - 0.5
