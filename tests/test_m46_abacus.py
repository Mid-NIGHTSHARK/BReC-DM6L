"""Pre-flight verification tests for Milestone 46 (Causal Random-Offset Abacus on BReC-DM6L)."""
from pathlib import Path
import tempfile

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer, summarize_optimizer_partition
from brec.brec_dm6l_abacus import (
    BReCDM6LAbacusConfig,
    BReCDM6LAbacusModel,
    StaticBReCDM6LAbacusEngine,
    build_digit_token_masks,
    make_dm6l_abacus_9m_config,
)
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN
from brec.morphloop_v13_1 import assert_no_zero_dim_params


def _build_toy_tok():
    corpus = (
        "def process_record(items):\n    return sum(items)\n"
        "secret_alpha = 4819\nassert secret_alpha == 4819\n"
        "ADD 4829 + 7395 = 12224\nADD 1056 + 2078 = 3134\nS=3; +4 *2 -> 4\n"
    ) * 40
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "toy.bin"
        out = Path(td) / "tok.json"
        src.write_bytes(corpus.encode("utf-8"))
        return build_morphchar_tokenizer(str(src), out, vocab_size=512, sample_mb=1.0, pattern=MORPHCHAR_V3_PATTERN)


def test_1_abacus_digit_positions_and_edge_cases():
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    is_bare, is_sp = build_digit_token_masks(vb_np)
    assert int(is_bare.sum()) == 10, f"Expected exactly 10 bare digits 0..9, got {is_bare.sum()}"

    cfg = BReCDM6LAbacusConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
    )
    model = BReCDM6LAbacusModel(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)

    s = "ADD 4829 + 7395 = 12224\nS=305;"
    ids = tok.encode(s).ids
    pos = np.asarray(model.compute_abacus_pos(mx.array([ids], dtype=mx.int32))[0]).tolist()
    toks_str = [tok.id_to_token(i) for i in ids]
    print(f"\n  [Abacus tokens->pos] {list(zip(toks_str, pos))}")

    # Extract runs of non-negative positions and verify exact [0,1,2,3], [0,1,2,3], [0,1,2,3,4], [0,1,2]
    runs, cur = [], []
    for p in pos:
        if p >= 0:
            if p == 0 and cur:
                runs.append(cur)
                cur = [p]
            else:
                cur.append(p)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    assert runs == [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3, 4], [0, 1, 2]], f"Wrong digit runs: {runs}"


def test_2_abacus_budget_and_0dim_guard():
    vb = np.full((8192, 16), 256, dtype=np.int32)
    for d in range(10):
        vb[d, 0] = 48 + d
    m = BReCDM6LAbacusModel(make_dm6l_abacus_9m_config(), vb)
    assert_no_zero_dim_params(m)
    p = summarize_optimizer_partition(m.trainable_parameters(), 8192)
    print(f"\n  [BReC-DM6L-Abacus-9M budget] total={p['total']/1e6:.3f}M (NM={p['normuon']/1e6:.2f}M, awd={p['adam_wd']/1e6:.2f}M)")
    assert 9.15e6 <= p["total"] <= 9.25e6


def test_3_abacus_causality_ckpt_and_mid_number_static_engine_parity():
    mx.random.seed(71)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = BReCDM6LAbacusConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=64,
    )
    model = BReCDM6LAbacusModel(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    model.abacus_emb.weight = mx.random.normal(model.abacus_emb.weight.shape) * 0.1
    model.fg2_branch.o_proj.weight = mx.random.normal(model.fg2_branch.o_proj.weight.shape) * 0.05
    mx.eval(model.parameters())

    # Real digit-heavy sequence split RIGHT IN THE MIDDLE OF A NUMBER AND ACROSS C=32
    text = "ADD 4829 + 7395 = 12224\nADD 1056 + 2078 = 3134\nADD 4829 + 7395 = 12224\n"
    ids_list = tok.encode(text).ids[:44]
    x1 = mx.array([ids_list], dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :22], (x1[:, 22:] + 1) % v_sz], axis=1)

    leak = float(mx.max(mx.abs(model(x1, use_checkpoint=False)[:, :22, :] - model(x2, use_checkpoint=False)[:, :22, :])).item())
    assert leak < 1e-5, f"Abacus causality leak: {leak}"

    # Checkpoint grad parity with random shift
    sh = mx.array([[7]], dtype=mx.int32)
    vg_no = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False, abacus_shift=sh)[0])
    vg_ck = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True, abacus_shift=sh)[0])
    _, g_no = vg_no(model, x1)
    _, g_ck = vg_ck(model, x1)
    mx.eval(g_no, g_ck)
    gdiff = max(float(mx.max(mx.abs(a - b)).item()) for (_, a), (_, b) in zip(tree_flatten(g_no), tree_flatten(g_ck)))
    assert gdiff < 1e-4, f"Abacus ckpt grad parity failed: {gdiff}"

    # StaticEngine parity across mid-number split + W=16 + C=32
    eng = StaticBReCDM6LAbacusEngine(model, global_cap=64)
    full = model(x1, use_checkpoint=False)
    # Pick a split point that lands INSIDE a digit run (pos >= 1)
    ab_pos_np = np.asarray(model.compute_abacus_pos(x1)[0])
    mid_digits = [i for i in range(15, 28) if ab_pos_np[i] >= 1]
    pre_len = mid_digits[0] + 1 if mid_digits else 20
    lp, st = eng.prefill(x1[:, :pre_len])
    md = float(mx.max(mx.abs(lp[0, -1, :] - full[0, pre_len - 1, :])).item())
    for t in range(pre_len, len(ids_list)):
        lt = eng.decode_one(int(x1[0, t].item()), st)
        md = max(md, float(mx.max(mx.abs(lt - full[0, t, :])).item()))
    print(f"\n  [Abacus causality={leak:.2e} | ckpt_gdiff={gdiff:.2e} | mid-number prefill={pre_len}->{len(ids_list)} diff={md:.2e}] PASSED")
    assert md < 1e-4, f"StaticBReCDM6LAbacusEngine parity failed: {md}"


def test_4_abacus_compiled_amp_v2_convergence_and_liveness():
    mx.random.seed(73)
    tok = _build_toy_tok()
    v_sz = tok.get_vocab_size()
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    cfg = BReCDM6LAbacusConfig(
        vocab_size=v_sz, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=32,
    )
    model = BReCDM6LAbacusModel(cfg, vb_np, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=32)
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, _, _, _ = build_v2_multi_optimizer(v_sz, peak_lr=2e-3, adam_lr=1.2e-3, total_steps=10, warmup_steps=2)
    opt.init(master)
    mx.eval(opt.state)

    vg = nn.value_and_grad(model, lambda m, x, sh: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=True, abacus_shift=sh)[:2])
    def _micro(x, sh):
        (loss, bpb), g = vg(model, x, sh)
        return loss, bpb, g
    def _apply(mp, g):
        g, _ = optim.clip_grad_norm(g, 1.0)
        nm = opt.apply_gradients(g, mp)
        model.update(to_bf16(nm))
        return nm
    c_grad = mx.compile(_micro, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(_apply, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    ids = tok.encode("ADD 4829 + 7395 = 12224\nADD 1056 + 2078 = 3134\n") .ids[:32]
    x = mx.array([ids, ids], dtype=mx.int32)
    bpbs = []
    for s in range(8):
        sh = mx.array([[s % 13], [(s + 3) % 13]], dtype=mx.int32)
        loss, bpb, g = c_grad(x, sh)
        mx.eval(loss, bpb, g)
        master = c_apply(master, to_fp32(g))
        mx.eval(master, model.state, opt.state)
        bpbs.append(round(float(bpb.item()), 3))

    ab_norm = float(mx.max(mx.abs(model.abacus_emb.weight.astype(mx.float32))).item())
    print(f"\n  [Abacus compiled AMP v2 BPBs] {bpbs} | abacus_emb_max={ab_norm:.4f}")
    assert bpbs[-1] < bpbs[0] - 0.5, f"Abacus AMP v2 failed to converge: {bpbs}"
    assert ab_norm > 1e-4, f"Zero-init abacus_emb stayed dead: {ab_norm}"
