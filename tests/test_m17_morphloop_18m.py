from pathlib import Path
import sys
import tempfile

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v2 import MorphLoopV2Config, MorphLoopV2Model, step_morphloop_v2_kv
try:
    from scripts.run_m17_morphloop_18m import (
        build_amp_morphloop_trainer,
        get_morphloop_18m_config,
        step_amp_accum2,
    )
except ModuleNotFoundError:
    from run_m17_morphloop_18m import (
        build_amp_morphloop_trainer,
        get_morphloop_18m_config,
        step_amp_accum2,
    )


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


def test_1_morphloop_18m_param_budget_and_strict_causality():
    print("\n=== M17 TEST 1: MorphLoop-v2-18M Param Budget (~17.99M) & Strict Causality ===")
    mx.random.seed(7)
    cfg = get_morphloop_18m_config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(f"  Params: total={p_tot:.2f}M | char_head={pc['char_head']/1e6:.2f}M | core4blk={pc['core']/1e6:.2f}M | mtp={pc['mtp']/1e6:.2f}M")
    assert 17.7 <= p_tot <= 18.3

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1), m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_18m_r3_kv_cache_parity_past_window():
    print("\n=== M17 TEST 2: MorphLoop-v2-18M (d=640, R=3) SWA Ring + 1-Global KV Exact Parity ===")
    mx.random.seed(9)
    cfg = get_morphloop_18m_config()
    cfg.vocab_size = 256
    cfg.swa_window = 8
    m = MorphLoopV2Model(cfg, np.random.randint(32, 122, size=(256, 12), dtype=np.int32))
    mx.eval(m.parameters())

    x = mx.random.randint(0, 256, (1, 20), dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff)
    h_pre, cache = step_morphloop_v2_kv(m, e_eff, x[:, :10], cache=None, offset=0)
    parts = [h_pre @ e_eff.T]
    for t in range(10, 20):
        h_t, cache = step_morphloop_v2_kv(m, e_eff, x[:, t : t + 1], cache=cache, offset=t)
        parts.append(h_t @ e_eff.T)
    inc_logits = mx.concatenate(parts, axis=1)
    mx.eval(full_logits, inc_logits)
    err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
    print(f"  d=640 R=3 max_logit_diff = {err:.2e} | local_rings={len(cache['loop_local'])} (cap={cache['prelude'][0].shape[2]})")
    assert err < 1e-5 and len(cache["loop_local"]) == 3 and cache["prelude"][0].shape[2] == 7


def test_3_amp_fp32_master_bf16_compute_trains_morphloop_cleanly():
    print("\n=== M17 TEST 3: FP32-Master + BF16-AMP + Muon Live Training on MorphLoop-v2 (R=3) ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphLoopV2Config(
        vocab_size=tok.get_vocab_size(), d_model=256, n_heads=4, n_kv_heads=2,
        d_ffn=512, id_rank=128, char_hidden=128, swa_window=16, n_loops=3, mtp_heads=1,
    )
    m = MorphLoopV2Model(cfg, vb)
    mx.eval(m.parameters())
    w_before = np.asarray(m.loop_local.q_proj.weight).copy()

    opt, c_grad, c_apply = build_amp_morphloop_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        bpb, gn, lr = step_amp_accum2(m, opt, c_grad, c_apply, x, x)
        assert not np.isnan(bpb) and not np.isnan(gn)
        lrs.append(round(lr, 5))
        bpbs.append(round(bpb, 3))

    dtypes = {v.dtype for _, v in tree_flatten(m.trainable_parameters())}
    w_delta = float(np.max(np.abs(np.asarray(m.loop_local.q_proj.weight) - w_before)))
    scales = [round(float(v), 4) for v in m.loop_step_scale.tolist()]
    print(f"  LRs={lrs} | BPBs={bpbs} | master_dtypes={dtypes} | q_delta={w_delta:.4f} | scales={scales}")
    assert dtypes == {mx.float32}
    assert max(lrs) >= 2.2e-3 and bpbs[-1] < bpbs[0] - 0.5 and w_delta > 1e-4


def test_4_morphloop_18m_checkpoint_save_reload_exact():
    print("\n=== M17 TEST 4: MorphLoop-v2-18M Save & Reload Exactness (0.00e+00) ===")
    mx.random.seed(17)
    cfg = get_morphloop_18m_config()
    cfg.vocab_size = 256
    m1 = MorphLoopV2Model(cfg, np.random.randint(32, 122, size=(256, 12), dtype=np.int32))
    mx.eval(m1.parameters())
    x = mx.random.randint(0, 256, (1, 16), dtype=mx.int32)
    y1 = m1(x)
    mx.eval(y1)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "v92_18m.safetensors"
        m1.save_weights(str(p))
        m2 = MorphLoopV2Model(cfg, np.asarray(m1._vocab_bytes))
        m2.load_weights(str(p))
        mx.eval(m2.parameters())
        y2 = m2(x)
        mx.eval(y2)
        diff = float(mx.max(mx.abs(y1 - y2)).item())
        print(f"  save_reload_max_diff = {diff:.2e}")
        assert diff == 0.0
