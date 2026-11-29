from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v2 import (
    MorphLoopV2Config,
    MorphLoopV2Model,
    generate_morphloop_v2_kv_cached,
    step_morphloop_v2_kv,
)
try:
    from scripts.run_m15b_morphloop_v2 import build_morphloop_v2_trainer
except ModuleNotFoundError:
    from run_m15b_morphloop_v2 import build_morphloop_v2_trainer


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


def test_1_morphloop_v2_param_budget_and_strict_causality():
    print("\n=== M15B TEST 1: MorphLoop-v2-7M (R=3) Param Budget (~6.66M) & 0.00e+00 Causality ===")
    mx.random.seed(7)
    cfg = MorphLoopV2Config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(f"  Params: total={p_tot:.2f}M | char_head={pc['char_head']/1e6:.2f}M | core4blk={pc['core']/1e6:.2f}M | mtp={pc['mtp']/1e6:.2f}M")
    assert 6.4 <= p_tot <= 6.9

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 32), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :16], mx.random.randint(0, cfg.vocab_size, (2, 16), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1), m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :16, :] - y2[:, :16, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_r3_swa_ring_plus_pinned_global_kv_parity_past_window():
    print("\n=== M15B TEST 2: R=3 SWA Ring + 1-Global KV Exact Parity Past Window (L=24 > W=8) ===")
    mx.random.seed(9)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3, mtp_heads=1,
    )
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())

    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\nADD 4829 + 7395 = 12224\n").ids[:24]
    x = mx.array([ids], dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff)

    h_pre, cache = step_morphloop_v2_kv(m, e_eff, x[:, :10], cache=None, offset=0)
    parts = [h_pre @ e_eff.T]
    for t in range(10, x.shape[1]):
        h_t, cache = step_morphloop_v2_kv(m, e_eff, x[:, t : t + 1], cache=cache, offset=t)
        parts.append(h_t @ e_eff.T)
    inc_logits = mx.concatenate(parts, axis=1)
    mx.eval(full_logits, inc_logits)
    err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
    print(f"  max_logit_diff={err:.2e} | local_rings={len(cache['loop_local'])} (cap W-1={cache['prelude'][0].shape[2]}) | global_len={cache['global'][0].shape[2]}")
    assert err < 1e-5 and len(cache["loop_local"]) == 3 and cache["prelude"][0].shape[2] == 7


def test_3_kv_cached_and_speculative_generation_bit_identical():
    print("\n=== M15B TEST 3: MorphLoop-v2 Folded E_eff, KV-Cached, & 1-Pass Speculative Parity ===")
    mx.random.seed(11)
    tok = _build_toy_tok()
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=8, n_loops=3, mtp_heads=1,
    )
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())

    pr = "def fibonacci(n):\n    if"
    txt_g, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=False)
    txt_s, _ = m.generate(pr, tok, max_new_bytes=48, temperature=0.0, use_speculative=True)
    txt_kv, st_kv = generate_morphloop_v2_kv_cached(m, tok, pr, max_new_bytes=48)
    print(f"  greedy==spec: {txt_g == txt_s} | greedy==kv_cached: {txt_g == txt_kv} | kv_kb={st_kv['kv_fp16_kb']}")
    assert txt_g == txt_s and txt_g == txt_kv


def test_4_compiled_muon_trains_morphloop_v2_cleanly():
    print("\n=== M15B TEST 4: Compiled Muon+AdamW Trains MorphLoop-v2 (R=3) & Updates Loop Scales ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV2Config(
        vocab_size=tok.get_vocab_size(), d_model=192, n_heads=6, n_kv_heads=2,
        d_ffn=384, id_rank=96, char_hidden=96, swa_window=16, n_loops=3, mtp_heads=1,
    )
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_morphloop_v2_trainer(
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

    scales = [round(float(v), 4) for v in m.loop_step_scale.tolist()]
    print(f"  LRs={[round(v, 5) for v in lrs]} | BPBs={[round(v, 3) for v in bpbs]} | step_scales={scales}")
    assert bpbs[0] < 5.5 and max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5
