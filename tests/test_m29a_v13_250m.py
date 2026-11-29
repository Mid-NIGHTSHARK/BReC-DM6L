from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop_v13 import MorphLoopV13Config, MorphLoopV13Model
from brec.normuon import NorMuon
from scripts.run_m25_overnight import _make_schedules, load_mc8k_data
from scripts.run_m26b_v12_1 import make_v12_1_muon_filter
from scripts.run_m29a_v13_250m import target_r_for_step


def test_1_v13_250m_phase_schedule_and_zero_normuon_leak():
    print("\n=== M29A TEST 1: Exact 25/25/50 Phase Schedule & Zero Embedding/Canon Leak into NorMuon ===")
    rs = [target_r_for_step(s, 100) for s in range(100)]
    assert rs.count(1) == 25 and rs.count(2) == 25 and rs.count(3) == 50

    cfg = MorphLoopV13Config()
    m = MorphLoopV13Model(cfg, np.random.randint(32, 122, (cfg.vocab_size, 16), dtype=np.int32))
    mx.eval(m.parameters())
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    flat = tree_flatten(m.trainable_parameters())
    bad = [k for k, v in flat if flt(k, v) and (max(v.shape) >= cfg.vocab_size or "emb" in k or "canon" in k or "sink" in k)]
    muon_p = sum(v.size for k, v in flat if flt(k, v))
    adam_p = sum(v.size for k, v in flat if not flt(k, v))
    print(f"  Phase counts (100 steps): R1=25, R2=25, R3=50 | NorMuon={muon_p/1e6:.2f}M | AdamW={adam_p/1e6:.2f}M")
    assert not bad and 4.9 <= muon_p / 1e6 <= 5.2


def test_2_v13_250m_trainer_converges_across_r1_r2_r3_on_real_mc8k():
    print("\n=== M29A TEST 2: BReC-v13-7M Real mc8k_v3 Compiled Convergence Across R=1 -> R=2 -> R=3 ===")
    data_dir = Path("data/mix_250mb")
    tok, tr, _, _, _, _, _ = load_mc8k_data(data_dir)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    mx.random.seed(42)
    cfg = MorphLoopV13Config(seq_len=64)
    m = MorphLoopV13Model(cfg, vb_np)
    mx.eval(m.parameters())

    muon_s, adam_s = _make_schedules(2.0e-3, 1.2e-3, 12, 3, 0.05)
    flt = make_v12_1_muon_filter(cfg.vocab_size)
    opt_nm = NorMuon(learning_rate=muon_s, momentum=0.95, beta2=0.95, weight_decay=0.08, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])

    def apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gn = optim.clip_grad_norm(grads, 1.0)
        opt.update(m, grads)
        return gn

    c_apply = mx.compile(apply_fn, inputs=[m.state, opt.state], outputs=[m.state, opt.state])
    seq = np.asarray(tr[:64], dtype=np.int32)
    x = mx.array(np.repeat(seq[None, :], 2, axis=0), dtype=mx.int32)

    bpbs = []
    for r_phase in (1, 2, 3):
        vg = nn.value_and_grad(m, lambda mdl, inp: mdl.compute_loss(inp, lens_mx, include_mtp=True, n_loops_override=r_phase, use_checkpoint=True)[:2])
        c_grad = mx.compile(lambda inp: (*vg(m, inp)[0], vg(m, inp)[1]), inputs=[m.state], outputs=[m.state])
        for _ in range(3):
            l0, b0, g0 = c_grad(x); mx.eval(l0, b0, g0)
            l1, b1, g1 = c_grad(x); mx.eval(l1, b1, g1)
            gn = c_apply(g0, g1); mx.eval(m.state, opt.state, gn)
            bpbs.append(round(float(b0.item()), 3))
    print(f"  Real mc8k_v3 Progressive R=[1,1,1, 2,2,2, 3,3,3] BPBs={bpbs}")
    assert bpbs[-1] < bpbs[0] - 0.8
