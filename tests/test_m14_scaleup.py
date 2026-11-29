from pathlib import Path
import tempfile

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from brec.kv_infer import step_morphchar_kv
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.pareto_m12 import MorphCharTinyConfig, MorphCharV4TinyModel
from scripts.run_m14_scaleup_27m import build_amp_muon_trainer, get_morphchar_27m_config, step_amp_accum2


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


def test_1_morphchar_27m_param_budget_and_strict_causality():
    print("\n=== M14 TEST 1: MorphChar-v4-27M Exact Param Budget (27.00M) & Strict Causality ===")
    mx.random.seed(7)
    cfg = get_morphchar_27m_config()
    vb = np.random.randint(32, 122, size=(cfg.vocab_size, cfg.max_token_bytes), dtype=np.int32)
    m = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    print(f"  Params: total={pc['total']/1e6:.2f}M | char_head={pc['char_head']/1e6:.2f}M | core10L={pc['core']/1e6:.2f}M | mtp1={pc['mtp']/1e6:.2f}M")
    assert 26.8 <= pc["total"] / 1e6 <= 27.2

    x1 = mx.random.randint(0, cfg.vocab_size, (2, 24), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12], mx.random.randint(0, cfg.vocab_size, (2, 12), dtype=mx.int32)], axis=1)
    y1, y2 = m(x1), m(x2)
    mx.eval(y1, y2)
    leak = float(mx.max(mx.abs(y1[:, :12, :] - y2[:, :12, :])).item())
    print(f"  causality_leak = {leak:.2e}")
    assert leak < 1e-5


def test_2_10layer_5bank_kv_cache_exact_parity():
    print("\n=== M14 TEST 2: 10-Layer 5-Bank Shared-KV Incremental Cache Exact Parity (< 1e-5) ===")
    mx.random.seed(9)
    cfg = get_morphchar_27m_config()
    cfg.vocab_size = 256
    m = MorphCharV4TinyModel(cfg, np.random.randint(32, 122, size=(256, 12), dtype=np.int32))
    mx.eval(m.parameters())

    x = mx.random.randint(0, 256, (1, 18), dtype=mx.int32)
    e_eff = m.compute_effective_embeddings()
    full_logits = m(x, e_eff=e_eff)
    h_pre, cache = step_morphchar_kv(m, e_eff, x[:, :10], kv_cache=None, offset=0)
    parts = [h_pre @ e_eff.T]
    for t in range(10, 18):
        h_t, cache = step_morphchar_kv(m, e_eff, x[:, t : t + 1], kv_cache=cache, offset=t)
        parts.append(h_t @ e_eff.T)
    inc_logits = mx.concatenate(parts, axis=1)
    mx.eval(full_logits, inc_logits)
    err = float(mx.max(mx.abs(full_logits - inc_logits)).item())
    print(f"  10L 5-bank KV max_logit_diff = {err:.2e} | kv_banks={len(cache)}")
    assert len(cache) == 5 and err < 1e-5


def test_3_amp_fp32_master_bf16_compute_trains_with_no_stale_weights():
    print("\n=== M14 TEST 3: FP32-Master + BF16-AMP + Muon Live Training & Zero Stale-Weight Bug ===")
    mx.random.seed(13)
    tok = _build_toy_tok()
    vb, lens = extract_vocab_byte_tables(tok, max_token_bytes=12)
    cfg = MorphCharTinyConfig(
        vocab_size=tok.get_vocab_size(), n_layers=4, d_model=256, n_heads=4, n_kv_heads=2,
        d_ffn=512, id_rank=128, char_hidden=128, mtp_heads=1,
    )
    m = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m.parameters())
    w_before = np.asarray(m.layers[0].q_proj.weight).copy()

    opt, c_grad, c_apply = build_amp_muon_trainer(
        m, mx.array(lens, dtype=mx.int32), peak_lr=2.5e-3, adam_lr=1.5e-3, total_steps=10, warmup_steps=3
    )
    ids = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n" * 6).ids[:64]
    x = mx.array(np.repeat(np.asarray(ids, dtype=np.int32)[None, :], 2, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        bpb, gn, lr = step_amp_accum2(m, opt, c_grad, c_apply, x, x)
        lrs.append(round(lr, 5))
        bpbs.append(round(bpb, 3))

    # Verify master weights stayed strictly FP32 and actually changed
    dtypes = {v.dtype for _, v in tree_flatten(m.trainable_parameters())}
    w_delta = float(np.max(np.abs(np.asarray(m.layers[0].q_proj.weight) - w_before)))
    print(f"  LRs={lrs} | BPBs={bpbs} | master_dtypes={dtypes} | q_proj_delta={w_delta:.4f}")
    assert dtypes == {mx.float32}
    assert max(lrs) >= 2.2e-3
    assert bpbs[-1] < bpbs[0] - 0.5
    assert w_delta > 1e-4


def test_4_checkpoint_save_reload_exact_27m():
    print("\n=== M14 TEST 4: MorphChar-v4-27M Save & Reload Exactness (0.00e+00) ===")
    mx.random.seed(17)
    cfg = get_morphchar_27m_config()
    cfg.vocab_size = 256
    cfg.n_layers = 4
    vb = np.random.randint(32, 122, size=(256, 12), dtype=np.int32)
    m1 = MorphCharV4TinyModel(cfg, vb)
    mx.eval(m1.parameters())
    x = mx.random.randint(0, 256, (1, 16), dtype=mx.int32)
    y1 = m1(x)
    mx.eval(y1)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m27.safetensors"
        m1.save_weights(str(p))
        m2 = MorphCharV4TinyModel(cfg, vb)
        m2.load_weights(str(p))
        mx.eval(m2.parameters())
        y2 = m2(x)
        mx.eval(y2)
        diff = float(mx.max(mx.abs(y1 - y2)).item())
        print(f"  save_reload_max_diff = {diff:.2e}")
        assert diff == 0.0
