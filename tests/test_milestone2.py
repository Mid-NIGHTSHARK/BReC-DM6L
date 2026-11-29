import json
import time
from pathlib import Path
import mlx.core as mx

from brec import BReCModel, get_config
from brec.baselines import DenseBPEModel, get_dense_config
from brec.data import encode_shard_to_tokens, train_bpe_tokenizer
from brec.synthetic import generate_algorithmic_corpus
from brec.train import (
    _optimizer_state_handles,
    build_compiled_brec_step,
    make_optimizer,
    run_training,
    set_optimizer_lr,
)


def test_0_multioptimizer_compile_parity():
    print("\n=== M2 TEST 0: MultiOptimizer + mx.compile Numerical Parity vs Eager ===")
    cfg = get_config("tiny")
    raw = generate_algorithmic_corpus(200, difficulty="train", seed=5)
    need = 4 * cfg.seq_len
    buf = (raw * ((need // len(raw)) + 1))[:need]
    batch = mx.array(list(buf), dtype=mx.int32).reshape(4, cfg.seq_len)

    losses = {}
    for mode, use_compile in [("eager", False), ("compiled", True)]:
        mx.random.seed(101)
        model = BReCModel(cfg)
        mx.eval(model.parameters())
        opt = make_optimizer("brec", peak_lr=2e-3, weight_decay=0.01)
        handles = _optimizer_state_handles(opt, "brec")
        step_fn = build_compiled_brec_step(
            model, opt, num_loops=3, is_soft_mtp=True, grad_clip=1.0, use_compile=use_compile, use_prior=True
        )
        traj = []
        for s in range(6):
            set_optimizer_lr(opt, "brec", 2e-3 * (1.0 - 0.1 * s))
            out = step_fn(batch, mx.array(0.5 if s < 3 else 0.0, dtype=mx.float32))
            mx.eval(model.state, *handles, *out)
            traj.append(float(out[1].item()))
        losses[mode] = traj

    max_diff = max(abs(a - b) for a, b in zip(losses["eager"], losses["compiled"]))
    print(f"  eager_bpb    = {[round(x, 4) for x in losses['eager']]}")
    print(f"  compiled_bpb = {[round(x, 4) for x in losses['compiled']]}")
    print(f"  max_abs_diff = {max_diff:.2e}")
    assert max_diff < 1e-3, f"MultiOptimizer compile divergence detected: {max_diff}"
    assert losses["compiled"][-1] < losses["compiled"][0] - 1.0, "Model did not learn across 6 steps!"


def test_1_step0_chunker_calibration():
    print("\n=== M2 TEST 1: Step-0 Dynamic Chunker Calibration ===")
    mx.random.seed(123)
    raw = generate_algorithmic_corpus(600, difficulty="train", seed=7)
    for preset in ("tiny", "38m"):
        cfg = get_config(preset)
        model = BReCModel(cfg)
        mx.eval(model.parameters())
        need = 4 * cfg.seq_len
        buf = (raw * ((need // len(raw)) + 1))[:need]
        x = mx.array(list(buf), dtype=mx.int32).reshape(4, cfg.seq_len)
        _, info = model(x, num_loops=2, training=False)
        mx.eval(info["chunk_aux"]["mean_chunk_size"], info["chunk_aux"]["overflow_frac"])
        csz = float(info["chunk_aux"]["mean_chunk_size"].item())
        ovf = float(info["chunk_aux"]["overflow_frac"].item())
        print(f"  {cfg.name:10s} | step0_chunk_sz={csz:6.2f} | overflow={ovf:.2f}")
        assert 2.0 <= csz <= 25.0, f"Step-0 chunk size uncalibrated: {csz:.2f}"


def test_2_baselines_parameter_and_flop_parity():
    print("\n=== M2 TEST 2: BReC vs. Dense BPE Parameter & Active-FLOP Parity ===")
    brec_38 = BReCModel(get_config("38m"))
    brec_85 = BReCModel(get_config("85m"))
    mx.eval(brec_38.parameters(), brec_85.parameters())

    print(
        f"  {'brec-38m':16s} | total={brec_38.count_parameters()['total']/1e6:6.2f}M "
        f"| active/byte={brec_38.estimate_active_params_per_byte()/1e6:6.2f}M"
    )
    print(
        f"  {'brec-85m':16s} | total={brec_85.count_parameters()['total']/1e6:6.2f}M "
        f"| active/byte={brec_85.estimate_active_params_per_byte()/1e6:6.2f}M"
    )

    for name in ("base-param-36m", "base-flop-85m", "base-param-76m", "base-flop-180m"):
        m = DenseBPEModel(get_dense_config(name))
        mx.eval(m.parameters())
        c = m.count_parameters()
        apb = m.estimate_active_params_per_byte(bytes_per_token=3.9)
        print(
            f"  {name:16s} | total={c['total']/1e6:6.2f}M (non-emb={c['non_embedding']/1e6:6.2f}M) "
            f"| active/byte={apb/1e6:6.2f}M"
        )
        assert c["total"] > 0


def test_3_m4max_38m_throughput_sweep():
    print("\n=== M2 TEST 3: M4 Max BReC-38M Throughput Sweep (Eager vs mx.compile) ===")
    cfg = get_config("38m")
    raw = generate_algorithmic_corpus(600, difficulty="train", seed=11)

    for batch_size, use_compile in [(4, False), (4, True), (8, True), (12, True)]:
        mx.clear_cache()
        mx.reset_peak_memory()
        model = BReCModel(cfg)
        model.set_dtype(mx.bfloat16)
        mx.eval(model.parameters())

        opt = make_optimizer("brec", peak_lr=6e-4, weight_decay=0.1)
        handles = _optimizer_state_handles(opt, "brec")
        step_fn = build_compiled_brec_step(
            model, opt, num_loops=4, is_soft_mtp=True, grad_clip=1.0, use_compile=use_compile, use_prior=True
        )
        need = batch_size * cfg.seq_len
        buf = (raw * ((need // len(raw)) + 1))[:need]
        batch = mx.array(list(buf), dtype=mx.int32).reshape(batch_size, cfg.seq_len)
        pw = mx.array(0.5, dtype=mx.float32)

        # Warmup (compile Metal graph)
        out = step_fn(batch, pw)
        mx.eval(model.state, *handles, *out)

        # Timed 4 steps
        n_steps = 4
        t0 = time.perf_counter()
        for _ in range(n_steps):
            out = step_fn(batch, pw)
            mx.eval(model.state, *handles, *out)
        dt = time.perf_counter() - t0

        peak_gb = mx.get_peak_memory() / (1024 ** 3)
        bps = (n_steps * batch_size * cfg.seq_len) / dt
        csz = float(out[2].item())
        ovf = float(out[3].item())
        tag = "compiled" if use_compile else "eager   "
        print(
            f"  B={batch_size:2d} | {tag} | peak_ram={peak_gb:5.2f} GB "
            f"| throughput={bps:8,.0f} bytes/sec | chunk_sz={csz:5.2f} | ovf={ovf:.2f}"
        )
        assert peak_gb < 22.0


def test_4_offline_end_to_end_race_and_benice(tmp_path: Path):
    print("\n=== M2 TEST 4: End-to-End Offline Race (BReC-tiny vs Base-tiny + BeNice!) ===")
    train_bytes = generate_algorithmic_corpus(4000, difficulty="train", seed=42)
    val_bytes = generate_algorithmic_corpus(500, difficulty="ood", seed=99)

    tr_bin = tmp_path / "train.bin"
    va_bin = tmp_path / "val.bin"
    tr_bin.write_bytes(train_bytes)
    va_bin.write_bytes(val_bytes)

    tok_path = tmp_path / "bpe_2k.json"
    train_bpe_tokenizer(str(tr_bin), str(tok_path), vocab_size=2048)
    _, _, bpt_tr = encode_shard_to_tokens(str(tr_bin), str(tok_path), str(tmp_path / "train.tok.bin"))
    _, _, bpt_va = encode_shard_to_tokens(str(va_bin), str(tok_path), str(tmp_path / "val.tok.bin"))
    print(f"  Empirical BPE ratio: train={bpt_tr:.3f} bytes/tok | val_ood={bpt_va:.3f} bytes/tok")

    res_brec = run_training(
        arch="brec",
        preset="tiny",
        train_shard=str(tr_bin),
        val_shard=str(va_bin),
        out_dir=str(tmp_path / "run_brec"),
        steps=60,
        batch_size=8,
        peak_lr=2e-3,
        benice_steps=4,
        use_bf16=False,
        use_compile=True,
        log_every=15,
        eval_every=60,
    )
    res_dense = run_training(
        arch="dense",
        preset="base-tiny",
        train_shard=str(tmp_path / "train.tok.bin"),
        val_shard=str(tmp_path / "val.tok.bin"),
        out_dir=str(tmp_path / "run_dense"),
        steps=60,
        batch_size=8,
        peak_lr=2e-3,
        use_bf16=False,
        use_compile=True,
        bytes_per_token=bpt_tr,
        log_every=15,
        eval_every=60,
    )
    # Print trajectory from JSONL for transparent architect review
    print("  -- BReC-tiny trajectory --")
    for line in (tmp_path / "run_brec" / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["phase"] == "pretrain":
            print(
                f"     step={r['step']:2d} | R={r['R']} | train_bpb={r['train_bpb']:.3f} "
                f"| chunk_sz={r['chunk_sz']:.2f} | ovf={r['overflow']:.2f} | gnorm={r['grad_norm']:.2f}"
            )
        elif r["step"] == 63:
            print(f"     benice final | bpb={r['bpb']:.3f} | shared_kv_bpb={r['shared_kv_bpb']:.3f}")

    print(
        f"  BReC-tiny  summary: train_bpb={res_brec['final_train_bpb']:.3f} "
        f"| val_ood_bpb={res_brec['final_val_bpb']:.3f} | {res_brec['avg_bytes_per_sec']:,.0f} B/s"
    )
    print(
        f"  Base-tiny  summary: train_bpb={res_dense['final_train_bpb']:.3f} "
        f"| val_ood_bpb={res_dense['final_val_bpb']:.3f} | {res_dense['avg_bytes_per_sec']:,.0f} B/s"
    )
    assert Path(res_brec["checkpoint"]).exists()
    assert Path(res_dense["checkpoint"]).exists()
    assert res_brec["final_train_bpb"] < 2.0
    assert res_dense["final_train_bpb"] < 2.0
