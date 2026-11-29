import mlx.core as mx
import numpy as np

from brec.lexbyte import LexByteConfig, LexByteModel, PatchShortlist, _last_real_byte_of_row
from brec.patchbyte import PAD_BYTE, pack_bytes_to_patches
from scripts.run_m7e_lexbyte import build_lexbyte_trainer


def _make_toy_shortlist() -> PatchShortlist:
    items = [
        b"def ", b"return ", b"    ", b"self.", b"if ", b"\n", b"the ", b"and ",
        b"0", b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9",
    ]
    return PatchShortlist(items, vocab_size=64)


def test_1_shortlist_mapping_and_exact_roundtrip():
    print("\n=== M7E TEST 1: Shortlist Mapping, Atomic Digits, & Exact Lossless Round-Trip ===")
    sl = _make_toy_shortlist()
    raw = b"def add(x, y):\n    return x + 4829\n"
    p_arr, _, _, _, _ = pack_bytes_to_patches(raw, p_max=8, include_tail=True, split_digits=True, code_delims=True)
    ids = sl.map_patches_array(p_arr)
    # Reconstruct via Head lookup when id < spell_id, else raw patch bytes
    rebuilt = bytearray()
    for row, pid in zip(p_arr.tolist(), ids.tolist()):
        if pid < sl.spell_id:
            rebuilt.extend(sl.id_to_bytes[pid])
        else:
            rebuilt.extend(b for b in row if b < PAD_BYTE)
    assert bytes(rebuilt) == raw
    # Verify digits 4,8,2,9 and keywords hit atomic head
    assert sl.lookup(b"return ") < sl.spell_id
    assert sl.lookup(b"    ") < sl.spell_id
    assert all(sl.lookup(bytes([d])) < sl.spell_id for d in range(48, 58))
    print(f"  patches={len(ids)} | atomic_hits={int(np.sum(ids < sl.spell_id))}/{len(ids)} | lossless_roundtrip=OK")


def test_2_lexbyte_param_budget_and_strict_causality():
    print("\n=== M7E TEST 2: LexByte-13M Param Budget & Strict Causality (0.00e+00) ===")
    mx.random.seed(7)
    cfg = LexByteConfig()
    m = LexByteModel(cfg)
    mx.eval(m.parameters())
    pc = m.count_parameters()
    p_tot = pc["total"] / 1e6
    print(
        f"  Params: total={p_tot:.2f}M | tied_head4k={pc['head_tied']/1e6:.2f}M "
        f"| enc={pc['encoder']/1e6:.2f}M | core8L={pc['core']/1e6:.2f}M | microdec={pc['micro_decoder']/1e6:.2f}M"
    )
    assert 12.5 <= p_tot <= 14.0

    x1 = mx.random.randint(32, 122, (2, 20, 8), dtype=mx.int32)
    i1 = mx.random.randint(0, cfg.vocab_shortlist, (2, 20), dtype=mx.int32)
    x2 = mx.concatenate([x1[:, :10, :], mx.random.randint(32, 122, (2, 10, 8), dtype=mx.int32)], axis=1)
    i2 = mx.concatenate([i1[:, :10], mx.random.randint(0, cfg.vocab_shortlist, (2, 10), dtype=mx.int32)], axis=1)

    h1, b1 = m(x1, i1)
    h2, b2 = m(x2, i2)
    mx.eval(h1, b1, h2, b2)
    inter_h = float(mx.max(mx.abs(h1[:, :10, :] - h2[:, :10, :])).item())
    inter_b = float(mx.max(mx.abs(b1[:, :10, :, :] - b2[:, :10, :, :])).item())

    x3_np = np.asarray(x1).copy()
    x3_np[:, 5, 4] = (x3_np[:, 5, 4] + 17) % 90 + 32
    _, b3 = m(mx.array(x3_np, dtype=mx.int32), i1)
    mx.eval(b3)
    intra_b = float(mx.max(mx.abs(b1[:, 5, :5, :] - b3[:, 5, :5, :])).item())

    print(f"  inter_head_leak={inter_h:.2e} | inter_byte_leak={inter_b:.2e} | intra_byte_leak={intra_b:.2e}")
    assert inter_h < 1e-5 and inter_b < 1e-5 and intra_b < 1e-5


def test_3_exact_train_inference_parity_and_generation():
    print("\n=== M7E TEST 3: Exact Train vs Step-by-Step Decoding Parity (Atomic + <SPELL>) ===")
    mx.random.seed(9)
    sl = _make_toy_shortlist()
    cfg = LexByteConfig(vocab_shortlist=sl.vocab_size)
    m = LexByteModel(cfg)
    mx.eval(m.parameters())

    raw = b"def fibonacci(n):\n    if n <= 1:\n        return n\n"
    p_arr, _, _, _, _ = pack_bytes_to_patches(raw, p_max=8, include_tail=True, split_digits=True, code_delims=True)
    ids = sl.map_patches_array(p_arr)
    px = mx.array(p_arr, dtype=mx.int32)[None, :, :]
    ix = mx.array(ids, dtype=mx.int32)[None, :]

    par_h, par_b = m(px, ix)
    h_prev = m.encode_and_run_core(px[:, :-1, :], ix[:, :-1])
    cond_core = h_prev[:, -1:, :]
    step_h = m.head_logits_from_cond(cond_core)
    prev_last = mx.array([[_last_real_byte_of_row(p_arr[-2].tolist())]], dtype=mx.int32)
    step_b = m.decode_spell_bytes(cond_core, px[:, -1:, :], prev_last)
    mx.eval(par_h, par_b, step_h, step_b)

    err_h = float(mx.max(mx.abs(par_h[0, -1, :] - step_h[0, 0, :])).item())
    err_b = float(mx.max(mx.abs(par_b[0, -1, :, :] - step_b[0, 0, :, :])).item())
    txt, st = m.generate("def fibonacci(n):\n    if ", sl, max_new_bytes=24, temperature=0.0)
    print(f"  head_logit_diff={err_h:.2e} | spell_logit_diff={err_b:.2e} | gen_stats={st}")
    assert err_h < 1e-5 and err_b < 1e-5
    assert st["bytes_generated"] > 0


def test_4_compiled_lr_schedule_trains_exact_chain_rule_loss():
    print("\n=== M7E TEST 4: Compiled Trainer Climbs LR & Drops Exact Chain-Rule BPB ===")
    mx.random.seed(13)
    sl = _make_toy_shortlist()
    cfg = LexByteConfig(
        vocab_shortlist=sl.vocab_size,
        n_core_layers=2,
        d_core=128,
        core_heads=4,
        core_kv_heads=2,
        core_ffn=256,
        d_loc=64,
        dec_ffn=128,
    )
    m = LexByteModel(cfg)
    mx.eval(m.parameters())

    opt, c_grad, c_apply = build_lexbyte_trainer(m, peak_lr=2e-3, total_steps=10, warmup_steps=3)
    raw = b"def add(a, b):\n    return self.custom_sum(a, b) + 4829\n" * 6
    p_arr, _, _, _, _ = pack_bytes_to_patches(raw, max_patches=32, p_max=8, split_digits=True, code_delims=True)
    ids = sl.map_patches_array(p_arr)
    px = mx.array(np.repeat(p_arr[None, :, :], 2, axis=0), dtype=mx.int32)
    ix = mx.array(np.repeat(ids[None, :], 2, axis=0), dtype=mx.int32)

    lrs, bpbs = [], []
    for _ in range(6):
        l0, bp0, tf0, g0 = c_grad(px, ix)
        mx.eval(l0, bp0, tf0, g0)
        l1, bp1, tf1, g1 = c_grad(px, ix)
        mx.eval(l1, bp1, tf1, g1)
        gn, lr_val = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr_val)
        lrs.append(float(lr_val.item()))
        bpbs.append(float(bp0.item()))

    print(f"  LRs across 6 compiled steps : {[round(v, 5) for v in lrs]}")
    print(f"  BPBs across 6 compiled steps: {[round(v, 3) for v in bpbs]}")
    assert max(lrs) >= 1.8e-3
    assert bpbs[-1] < bpbs[0] - 1.5
