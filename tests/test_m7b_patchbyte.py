import mlx.core as mx
import numpy as np

from brec.patchbyte import (
    PAD_BYTE,
    PatchByteConfig,
    PatchByteModel,
    _last_k_real_bytes_of_row,
    get_patchbyte_config,
    pack_bytes_to_patches,
)
from scripts.run_m7b_patchbyte import build_optimizer, make_compiled_accum_trainer


def test_1_patcher_code_morphology_and_per_digit_causality():
    print("\n=== M7D TEST 1: Code-Morphology + Per-Digit Patcher (0.00e+00 Lookahead) ===")
    samples = [
        b"The quick brown fox jumps over the lazy dog because education matters.\n",
        b"def fibonacci(n):\n    if n <= 1:\n        return self.assert_equal(module.load.count)\n",
        b"S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n",
    ]
    for s in samples:
        patches, consumed, tail, _, _ = pack_bytes_to_patches(
            s, p_max=8, include_tail=True, split_digits=True, code_delims=True
        )
        rebuilt = bytes(int(b) for row in patches for b in row if b < PAD_BYTE)
        assert rebuilt == s
        assert consumed == len(s) and tail == []
        cut = len(s) // 2
        p_a, _, _, _, _ = pack_bytes_to_patches(s[:cut], p_max=8, include_tail=False, split_digits=True, code_delims=True)
        mutated = s[:cut] + bytes([(b ^ 0x1F) for b in s[cut:]])
        p_b, _, _, _, _ = pack_bytes_to_patches(mutated, p_max=8, include_tail=False, split_digits=True, code_delims=True)
        assert np.array_equal(p_a, p_b[: len(p_a)])
        vis = "|".join(bytes(int(b) for b in row if b < PAD_BYTE).decode("utf-8", errors="replace") for row in patches)
        print(f"  mean={len(s)/len(patches):.2f} B/p | {vis.replace(chr(10), '\\n')}")
        if b"assert_equal" in s:
            assert "|self.|assert_|equal(|module.|load.|count)|" in vis
        if b"4829" in s:
            assert "|4|8|2|9|" in vis and "|1|2|2|2|4|" in vis


def test_2_patchbyte_v3_strict_causality_and_param_budget():
    print("\n=== M7D TEST 2: PatchByte-v3 Causality (0.00e+00) & Exact Param Budget ===")
    mx.random.seed(7)
    cfg = get_patchbyte_config("patchbyte-v3-15m")
    m = PatchByteModel(cfg)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    p_act = pc["active_neural"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | active_neural={p_act:.2f}M | sparse_hash={pc['sparse_hash']/1e6:.2f}M "
        f"| enc={pc['encoder_dense']/1e6:.2f}M | core8L={pc['core']/1e6:.2f}M | unpack={pc['unpacker']/1e6:.2f}M | microdec={pc['micro_decoder']/1e6:.2f}M"
    )
    assert 14.0 <= p_tot <= 15.8
    assert 11.8 <= p_act <= 13.3

    x1 = mx.random.randint(32, 122, (2, 24, 8), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :12, :], mx.random.randint(32, 122, (2, 12, 8), dtype=mx.int32)], axis=1)
    y1 = m(x1)
    y2 = m(x2)
    mx.eval(y1, y2)
    inter_leak = float(mx.max(mx.abs(y1[:, :12, :, :] - y2[:, :12, :, :])).item())

    x3_np = np.asarray(x1).copy()
    x3_np[:, 5, 4] = (x3_np[:, 5, 4] + 17) % 90 + 32
    y3 = m(mx.array(x3_np, dtype=mx.int32))
    mx.eval(y3)
    intra_leak = float(mx.max(mx.abs(y1[:, 5, :5, :] - y3[:, 5, :5, :])).item())

    print(f"  inter_patch_leak = {inter_leak:.2e} | intra_patch_leak = {intra_leak:.2e}")
    assert inter_leak < 1e-5
    assert intra_leak < 1e-5


def test_3_exact_train_inference_logit_parity_with_dec_prefix_hash():
    print("\n=== M7D TEST 3: Exact Parallel-Forward vs Step-by-Step Decoding Parity (4-Byte Tail + DecHash) ===")
    mx.random.seed(9)
    cfg = get_patchbyte_config("patchbyte-v3-15m")
    m = PatchByteModel(cfg)
    mx.eval(m.parameters())
    raw = b"def fibonacci(n):\n    if n <= 1:\n        return self.assert_equal(module.load.count)\n"
    p_arr, _, _, _, _ = pack_bytes_to_patches(raw, p_max=8, include_tail=True, split_digits=True, code_delims=True)
    x = mx.array(p_arr, dtype=mx.int32)[None, :, :]

    par_logits = m(x)[0, -2, :, :]  # check second-to-last patch ('count)') with real 4-byte prev tail

    h_prev, _ = m.encode_and_run_core(x[:, :-2, :])
    cond_core = h_prev[:, -1:, :]
    tail4 = mx.array([[_last_k_real_bytes_of_row(p_arr[-3].tolist(), k=4)]], dtype=mx.int32)
    step_logits, _, _ = m.decode_patches(cond_core, x[:, -2:-1, :], tail4)
    step_logits = step_logits[0, 0, :, :]
    mx.eval(par_logits, step_logits)

    err = float(mx.max(mx.abs(par_logits - step_logits)).item())
    _, st = m.generate("def fibonacci(n):\n    if ", max_new_bytes=24, temperature=0.0)
    print(f"  train_vs_infer_max_logit_diff = {err:.2e} | gen_stats={st}")
    assert err < 1e-5
    assert st["bytes_generated"] == 24.0


def test_4_compiled_multioptimizer_lr_schedule_climbs_and_trains_v3():
    print("\n=== M7D TEST 4: Compiled MultiOptimizer LR Schedule Climbs & Trains PatchByte-v3 ===")
    mx.random.seed(13)
    cfg = PatchByteConfig(
        n_core_layers=2,
        d_core=128,
        core_heads=4,
        core_kv_heads=2,
        core_ffn=256,
        d_loc=64,
        dec_ffn=128,
        hash_p1=1021,
        hash_p2=1031,
        hash_dim=16,
        dec_hash_p1=1021,
        dec_hash_p2=1031,
        dec_hash_dim=8,
    )
    m = PatchByteModel(cfg)
    mx.eval(m.parameters())

    opt, lr_owner = build_optimizer(peak_lr=2e-3, total_steps=10, warmup_steps=3, has_hash=True, hash_lr_mult=2.5)
    c_grad, c_apply = make_compiled_accum_trainer(m, opt, lr_owner)

    raw = b"def add(a, b):\n    return self.add(a, b)\n" * 6
    p_arr, _, _, _, _ = pack_bytes_to_patches(raw, max_patches=32, p_max=8, split_digits=True, code_delims=True)
    x = mx.array(np.repeat(p_arr[None, :, :], 2, axis=0), dtype=mx.int32)

    lrs = []
    bpbs = []
    for _ in range(6):
        l0, bp0, eg0, dg0, g0 = c_grad(x)
        mx.eval(l0, bp0, eg0, dg0, g0)
        l1, bp1, eg1, dg1, g1 = c_grad(x)
        mx.eval(l1, bp1, eg1, dg1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    print(f"  LRs across 6 compiled steps : {[round(v, 5) for v in lrs]}")
    print(f"  BPBs across 6 compiled steps: {[round(v, 3) for v in bpbs]}")
    assert max(lrs) >= 1.8e-3, f"LR stayed frozen! {lrs}"
    assert bpbs[-1] < bpbs[0] - 1.5, f"Model failed to learn quickly! {bpbs}"
