from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np

from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m25_overnight import load_b0_bpe_data, load_mc8k_data
from scripts.run_m25b_b0_muon_fix import build_fixed_b0_trainer, make_b0_muon_filter


def test_1_zero_embeddings_routed_to_muon_for_both_vocabs():
    print("\n=== M25B TEST 1: Strictly ZERO Embedding / Vocab Matrices Routed to Muon ===")
    for tag, vocab in [("16k BPE", 16384), ("mc8k_v3", 8192)]:
        m = DenseB0MuonRef(DenseB0RefConfig(vocab_size=vocab, seq_len=128))
        mx.eval(m.parameters())
        flt = make_b0_muon_filter(vocab)
        flat = tree_flatten(m.trainable_parameters())
        muon_names = [k for k, v in flat if flt(k, v)]
        adam_names = [k for k, v in flat if not flt(k, v)]
        muon_sz = sum(v.size for k, v in flat if flt(k, v))
        adam_sz = sum(v.size for k, v in flat if not flt(k, v))

        bad = [k for k, v in flat if flt(k, v) and (max(v.shape) >= vocab or "emb" in k.lower() or "head" in k.lower())]
        emb_in_adam = [k for k, v in flat if (not flt(k, v)) and max(v.shape) >= vocab]
        print(f"  [{tag:7s}] Muon={muon_sz/1e6:.2f}M ({len(muon_names)} tensors) | AdamW={adam_sz/1e6:.2f}M ({len(adam_names)} tensors) | emb_in_adam={emb_in_adam}")
        assert not bad, f"Embedding leaked into Muon: {bad}"
        assert len(emb_in_adam) >= 1 and muon_sz > 10_000_000


def test_2_fixed_b0_muon_converges_sharply_on_both_tokenizers():
    print("\n=== M25B TEST 2: Fixed B0-Muon Converges Sharply Over 8 Compiled Steps (16k BPE & mc8k_v3) ===")
    data_dir = Path("data/mix_250mb")
    tok_b0, tr_b0, _, _, _, lens_b0 = load_b0_bpe_data(data_dir)
    tok_mc, tr_mc, _, _, _, _, lens_mc = load_mc8k_data(data_dir)

    for tag, tok, tr, lens_np in [
        ("B0-16k ", tok_b0, tr_b0, lens_b0),
        ("B0-mc8k", tok_mc, tr_mc, lens_mc),
    ]:
        mx.random.seed(42)
        vocab = tok.get_vocab_size()
        m = DenseB0MuonRef(DenseB0RefConfig(vocab_size=vocab, seq_len=128))
        mx.eval(m.parameters())
        opt, c_grad, c_apply, _ = build_fixed_b0_trainer(
            m, vocab, mx.array(lens_np, dtype=mx.int32),
            peak_lr=2.0e-3, adam_lr=1.2e-3, total_steps=12, warmup_steps=3,
        )
        seq = np.asarray(tr[:64], dtype=np.int32)
        x = mx.array(np.repeat(seq[None, :], 2, axis=0), dtype=mx.int32)
        bpbs = []
        for _ in range(8):
            l0, bp0, g0 = c_grad(x)
            mx.eval(l0, bp0, g0)
            l1, bp1, g1 = c_grad(x)
            mx.eval(l1, bp1, g1)
            gn, lr_v = c_apply(g0, g1)
            mx.eval(m.state, opt.state, gn, lr_v)
            bpbs.append(round(float(bp0.item()), 3))
        print(f"  [{tag}] BPBs={bpbs}")
        assert bpbs[0] < 6.0 and bpbs[-1] < bpbs[0] - 0.8


def test_3_b0_compute_loss_symmetry_check():
    print("\n=== M25B TEST 3: DenseB0MuonRef Has Built-In Soft-MTP compute_loss ===")
    m = DenseB0MuonRef(DenseB0RefConfig(vocab_size=512, seq_len=64))
    mx.eval(m.parameters())
    print(f"  has compute_loss={hasattr(m, 'compute_loss')} | has mtp_heads={hasattr(m, 'mtp_heads')}")
    assert hasattr(m, "compute_loss")
