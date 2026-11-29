import time
from pathlib import Path
import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_map

from brec import BReCModel, get_config
from brec.eval import eval_brec_bpb_and_shared_kv, generate_brec_greedy, generate_brec_speculative
from brec.synthetic import generate_algorithmic_corpus
from brec.train import (
    _optimizer_state_handles,
    build_compiled_brec_grad,
    build_compiled_brec_step,
    make_optimizer,
    run_training,
)


def test_1_power_of_2_max_chunks_speed_recovery():
    print("\n=== M3 TEST 1: Power-of-2 max_chunks=512 Speed Recovery (BReC-38M, B=8, bf16) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_config("38m")
    assert cfg.max_chunks == 512

    model = BReCModel(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    opt = make_optimizer("brec", peak_lr=6e-4, weight_decay=0.1)
    handles = _optimizer_state_handles(opt, "brec")
    step_fn = build_compiled_brec_step(
        model, opt, num_loops=4, is_soft_mtp=True, grad_clip=1.0, use_compile=True, use_prior=True
    )

    raw = generate_algorithmic_corpus(800, difficulty="train", seed=17)
    need = 8 * cfg.seq_len
    buf = (raw * ((need // len(raw)) + 1))[:need]
    batch = mx.array(list(buf), dtype=mx.int32).reshape(8, cfg.seq_len)
    pw = mx.array(0.5, dtype=mx.float32)

    out = step_fn(batch, pw)
    mx.eval(model.state, *handles, *out)

    t0 = time.perf_counter()
    for _ in range(4):
        out = step_fn(batch, pw)
        mx.eval(model.state, *handles, *out)
    dt = time.perf_counter() - t0

    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (4 * 8 * cfg.seq_len) / dt
    print(
        f"  BReC-38M (M=512, B=8) | peak_ram={peak_gb:.2f} GB "
        f"| throughput={bps:,.0f} bytes/sec | chunk_sz={float(out[2].item()):.2f} | ovf={float(out[3].item()):.2f}"
    )
    assert peak_gb < 10.0


def test_2_grad_accum_numerical_parity():
    print("\n=== M3 TEST 2: Flat-Memory Gradient Accumulation Numerical Parity ===")
    cfg = get_config("tiny")
    raw = generate_algorithmic_corpus(150, difficulty="train", seed=3)
    need = 4 * cfg.seq_len
    buf = (raw * ((need // len(raw)) + 1))[:need]
    batch = mx.array(list(buf), dtype=mx.int32).reshape(4, cfg.seq_len)
    pw = mx.array(0.5, dtype=mx.float32)

    # Mode A: grad_accum=1 on batch
    mx.random.seed(55)
    m1 = BReCModel(cfg)
    mx.eval(m1.parameters())
    o1 = make_optimizer("brec", peak_lr=1e-3, weight_decay=0.01)
    h1 = _optimizer_state_handles(o1, "brec")
    s1 = build_compiled_brec_step(m1, o1, num_loops=3, is_soft_mtp=True, grad_clip=1.0, use_compile=True)
    for _ in range(3):
        out1 = s1(batch, pw)
        mx.eval(m1.state, *h1, *out1)

    # Mode B: grad_accum=2 repeating identical batch (must yield exact same averaged gradient & update)
    mx.random.seed(55)
    m2 = BReCModel(cfg)
    mx.eval(m2.parameters())
    o2 = make_optimizer("brec", peak_lr=1e-3, weight_decay=0.01)
    h2 = _optimizer_state_handles(o2, "brec")
    g2 = build_compiled_brec_grad(m2, num_loops=3, is_soft_mtp=True, use_compile=True)
    for _ in range(3):
        acc = None
        for _ in range(2):
            l_m, b_m, c_m, o_m, gm = g2(batch, pw)
            acc = gm if acc is None else tree_map(mx.add, acc, gm)
            mx.eval(m2.state, acc, b_m)
        acc = tree_map(lambda x: x * 0.5, acc)
        acc, _ = optim.clip_grad_norm(acc, 1.0)
        o2.update(m2, acc)
        mx.eval(m2.state, *h2)

    diff = abs(float(out1[1].item()) - float(b_m.item()))
    print(f"  grad_accum=1 bpb={float(out1[1].item()):.5f} | grad_accum=2 bpb={float(b_m.item()):.5f} | diff={diff:.2e}")
    assert diff < 1e-4


def test_3_lossless_self_speculative_decoding_and_plain_loop_toggle(tmp_path: Path):
    print("\n=== M3 TEST 3: Lossless Self-Speculative Decoding Parity & Plain-Loop Toggle ===")
    mx.random.seed(7)
    cfg = get_config("tiny")
    model = BReCModel(cfg)
    mx.eval(model.parameters())

    prompt = b"def fib(n):\n    a, b = 0, 1\n"
    out_greedy, st_g = generate_brec_greedy(model, prompt, max_new_bytes=20, num_loops=4, stop_byte=None)
    out_spec, st_s = generate_brec_speculative(model, prompt, max_new_bytes=20, num_loops=4, stop_byte=None)

    print(f"  greedy_bytes == spec_bytes : {out_greedy == out_spec}")
    print(
        f"  greedy passes={int(st_g['passes'])} | spec passes={int(st_s['passes'])} "
        f"| bytes/pass={st_s['bytes_per_pass']:.2f}"
    )
    assert out_greedy == out_spec, f"Speculative mismatch!\nGreedy: {out_greedy!r}\nSpec:   {out_spec!r}"

    # Verify Ablation 2 (--plain-loop) & grad_accum=2 run end-to-end cleanly
    raw = generate_algorithmic_corpus(400, difficulty="train", seed=12)
    tr_bin = tmp_path / "train.bin"
    tr_bin.write_bytes(raw)
    res = run_training(
        arch="brec",
        preset="tiny",
        train_shard=str(tr_bin),
        val_shard=str(tr_bin),
        out_dir=str(tmp_path / "plain_run"),
        steps=8,
        batch_size=4,
        grad_accum=2,
        peak_lr=1e-3,
        plain_loop=True,
        use_bf16=False,
        use_compile=True,
        log_every=4,
        eval_every=8,
    )
    eval_res = eval_brec_bpb_and_shared_kv(model, str(tr_bin), num_loops=4, batch_size=2, max_batches=2)
    print(f"  plain-loop run bpb={res['final_train_bpb']:.3f} | eval_shared_kv={eval_res}")
    assert res["final_train_bpb"] > 0.0
