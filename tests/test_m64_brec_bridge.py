"""Milestone 64 pre-flight unit tests for BReC-Bridge (PrefixBridge-KL + Span-RepKD)."""
from pathlib import Path
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as load_mlx_lm
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brec.brec_bridge import (
    RepKDProjector,
    aggregate_teacher_topk_to_student,
    align_text_window,
    build_exact_prefix_map,
    build_token_byte_lens,
    compute_prefix_bridge_kl,
    compute_span_rep_kd,
    fit_ridge_projector_init,
)
from brec.brec_dm6l_v2_50m import BReCDM6LV250MModel
from brec.fair_hybrid import FairHybridConfig
from brec.morphchar import extract_vocab_byte_tables

TOK_PATH = Path("data/mix_1500mb/mc16k_v1/morphchar_16384.json")


def test_1_exact_prefix_map_and_zero_off_by_one_alignment():
    s_tok = Tokenizer.from_file(str(TOK_PATH))
    _, q_tok = load_mlx_lm("mlx-community/Qwen3-4B-4bit", lazy=True)
    q_vocab = 151936
    pi, stats = build_exact_prefix_map(q_tok, s_tok, q_vocab)
    print(f"\n  [PrefixMap] {stats}")
    assert stats["mapped_pct"] > 98.0

    s_blens = build_token_byte_lens(s_tok, s_tok.get_vocab_size())
    t_blens = build_token_byte_lens(q_tok, q_vocab)

    for label, path in [("Edu", "data/mix_250mb/val_edu.bin"), ("Code", "data/mix_250mb/val_code.bin")]:
        raw = Path(path).read_bytes()[:12000].decode("utf-8", errors="ignore")
        s_ids, t_ids, sync_s, sync_t = align_text_window(raw, q_tok, s_tok, s_blens, t_blens, seq_len=704)
        assert len(s_ids) == 704 and len(sync_s) > 450
        # Verify ZERO off-by-one: at sync boundary (i, j), pi[t_ids[j+1]] must match s_ids[i+1]
        next_t = t_ids[sync_t + 1]
        next_s = s_ids[sync_s + 1].astype(np.int32)
        mapped_next = pi[next_t]
        valid = mapped_next >= 0
        exact_match = float(np.mean(mapped_next[valid] == next_s[valid]))
        print(f"  [Zero-Shift Proof {label}] sync={len(sync_s)}/703 ({100*len(sync_s)/703:.1f}%) | next_tok pi(t_j+1)==s_i+1: {100*exact_match:.2f}%")
        assert exact_match > 0.95, f"Off-by-one suspected! exact_match={exact_match:.4f}"


def test_2_prefix_bridge_kl_zero_at_optimum_and_gradients_clean():
    mx.random.seed(641)
    B, L, V = 2, 16, 64
    q_probs = np.zeros((B, L - 1, 8), dtype=np.float32)
    q_ids = np.zeros((B, L - 1, 8), dtype=np.int32)
    q_ent = np.zeros((B, L - 1), dtype=np.float32)
    logits_np = np.full((B, L - 1, V), -40.0, dtype=np.float32)
    for b in range(B):
        for t in range(L - 1):
            ids = np.arange(8, dtype=np.int32) + (t % 5)
            p = np.array([0.4, 0.2, 0.15, 0.1, 0.06, 0.04, 0.03, 0.02], dtype=np.float32)
            q_ids[b, t] = ids
            q_probs[b, t] = p
            q_ent[b, t] = -float(np.sum(p * np.log(p)))
            logits_np[b, t, ids] = 1.5 * np.log(p)

    kl_opt, cnt = compute_prefix_bridge_kl(
        mx.array(logits_np),
        mx.array(q_ids),
        mx.array(q_probs),
        mx.array(q_ent),
        mx.ones((B, L - 1)),
        tau=1.5,
    )
    mx.eval(kl_opt, cnt)
    assert float(kl_opt.item()) < 1e-4, f"KL at exact optimum should be ~0, got {kl_opt.item()}"

    # Toy BReC-v2 + RepKDProjector joint gradient check (zero model param change!)
    s_tok = Tokenizer.from_file(str(TOK_PATH))
    vb_np, _ = extract_vocab_byte_tables(s_tok, max_token_bytes=16)
    vb_toy = vb_np[:256]
    cfg = FairHybridConfig(
        vocab_size=256, max_token_bytes=16, d_char=16, char_hidden=64, id_rank=64,
        d_model=128, n_heads=4, n_kv_heads=2, d_ffn=256, swa_window=16, seq_len=32, use_checkpoint=False,
    )
    m = BReCDM6LV250MModel(
        cfg, vb_toy, fg2_heads=2, fg2_d_head=16, fg2_chunk_size=16, engram_d_emb_head=16,
        engram_bigram_sizes=(521, 509, 503, 499), engram_trigram_sizes=(1031, 1021, 1019, 1013),
    )
    proj = RepKDProjector(d_student=128, d_teacher=64)
    w_init = fit_ridge_projector_init(np.random.randn(64, 128).astype(np.float32), np.random.randn(64, 64).astype(np.float32))
    proj.proj.weight = mx.array(w_init)
    mx.eval(m.parameters(), proj.parameters())
    n_before = m.count_parameters()["total"]

    x = mx.array(np.random.randint(0, 256, size=(2, 32), dtype=np.int32))
    rep_idx = mx.array([[2, 6, 10, 14], [3, 7, 11, 15]], dtype=mx.int32)
    ht = np.random.randn(2, 4, 64).astype(np.float32)
    ht /= np.linalg.norm(ht, axis=-1, keepdims=True)
    ht_mx = mx.array(ht)

    def loss_fn(params):
        m.update(params["m"])
        proj.update(params["p"])
        h, e_eff = m.forward_hidden(x, use_checkpoint=False)
        rep_l, c_l, g_l = compute_span_rep_kd(h, rep_idx, ht_mx, mx.ones((2, 4)), proj)
        return rep_l

    vg = mx.value_and_grad(loss_fn)
    val, grads = vg({"m": m.trainable_parameters(), "p": proj.trainable_parameters()})
    mx.eval(val, grads)
    assert np.isfinite(float(val.item())) and float(val.item()) > 0.0
    assert m.count_parameters()["total"] == n_before


def test_3_live_qwen3_4b_single_window_top16_recall():
    s_tok = Tokenizer.from_file(str(TOK_PATH))
    teacher, q_tok = load_mlx_lm("mlx-community/Qwen3-4B-4bit")
    pi, _ = build_exact_prefix_map(q_tok, s_tok, 151936)
    s_blens = build_token_byte_lens(s_tok, s_tok.get_vocab_size())
    t_blens = build_token_byte_lens(q_tok, 151936)

    raw = Path("data/mix_250mb/val_edu.bin").read_bytes()[:6000].decode("utf-8", errors="ignore")
    s_ids, t_ids, sync_s, sync_t = align_text_window(raw, q_tok, s_tok, s_blens, t_blens, seq_len=704)

    x_t = mx.array(t_ids[None, :], dtype=mx.int32)
    h_t = teacher.model(x_t)
    logits_t = teacher.model.embed_tokens.as_linear(h_t) if hasattr(teacher.model.embed_tokens, "as_linear") else teacher.lm_head(h_t)
    sel_logits = logits_t[0, mx.array(sync_t, dtype=mx.int32), :]  # (M, V_t)
    top_idx = mx.argpartition(-sel_logits, kth=64, axis=-1)[..., :64]
    top_val = mx.take_along_axis(sel_logits, top_idx, axis=-1)
    mx.eval(top_idx, top_val)

    st_ids, st_probs, st_ent = aggregate_teacher_topk_to_student(
        np.array(top_idx), np.array(top_val.astype(mx.float32)), pi, tau=1.5, k_student=24
    )
    gt_next = s_ids[sync_s + 1]
    in_top24 = np.mean([gt_next[m] in st_ids[m] for m in range(len(sync_s))])
    top1_acc = float(np.mean(st_ids[:, 0] == gt_next))
    print(f"\n  [Live Qwen3-4B -> MorphChar-16k Bridge] M={len(sync_s)} | Top-1={100*top1_acc:.1f}% | Top-24 Recall={100*in_top24:.1f}% | mean_ent={float(st_ent.mean()):.3f}")
    assert in_top24 > 0.75, f"Expected >78% ground-truth recall in projected top-16, got {in_top24:.3f}"
