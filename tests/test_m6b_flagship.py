from pathlib import Path
import tempfile

import mlx.core as mx

from brec import BReCModel, get_config
from brec.baselines import DenseBPEModel, get_dense_config
from brec.eval import eval_algo_answer_bpb
from brec.synthetic import generate_algorithmic_corpus
from brec.train import run_training


def test_1_v2c_order_scaled_prime_buckets_and_param_parity():
    print("\n=== M6B TEST 1: ByteHash-v2c-20M Order-Scaled Prime Buckets & Exact Iso-Param Budget ===")
    cfg = get_config("bytehash-v2c-20m")
    m = BReCModel(cfg)
    mx.eval(m.parameters())

    c = m.count_parameters()
    apb = m.estimate_active_params_per_byte()
    expected = (2053, 4093, 8191, 16381, 20011, 23003)
    assert m.byte_memory.order_buckets == expected
    assert len(m.byte_memory.tables) == 12
    assert m.byte_memory.tables[0].weight.shape == (2053, 24)
    assert m.byte_memory.tables[-1].weight.shape == (23003, 24)
    print(
        f"  bytehash-v2c-20m | total={c['total']/1e6:6.2f}M | mem={c['byte_memory']/1e6:5.2f}M "
        f"| act/B={apb/1e6:5.2f}M | buckets={m.byte_memory.order_buckets}"
    )
    assert c["total"] <= 19.05e6
    assert apb <= 6.30e6
    assert cfg.byte_memory_core_cond_dec is True
    assert cfg.byte_memory_dropout == 0.10


def test_2_v2c_strict_causality_and_zero_skip_gate2_isolation():
    print("\n=== M6B TEST 2: ByteHash-v2c-20M Causality (0.00e+00) & Gate 2 Zero-Skip Isolation ===")
    mx.random.seed(29)
    cfg = get_config("bytehash-v2c-20m")
    cfg.seq_len = 128
    cfg.max_chunks = 64
    m = BReCModel(cfg)
    mx.eval(m.parameters())

    x1 = mx.random.randint(32, 122, (2, 128))
    x2 = mx.concatenate([x1[:, :-16], mx.random.randint(32, 122, (2, 16))], axis=1)
    l1, _ = m(x1, num_loops=1, training=False)
    l2, _ = m(x2, num_loops=1, training=False)
    mx.eval(l1, l2)
    leak = float(mx.max(mx.abs(l1[:, :-16, :] - l2[:, :-16, :])).item())

    h1 = mx.random.normal((2, 16, cfg.d_byte))
    h2 = mx.random.normal((2, 16, cfg.d_byte))
    yc = mx.random.normal((2, 16, cfg.d_byte))
    mv = mx.random.normal((2, 16, cfg.d_byte))
    _, a1 = m.byte_memory.apply_dec_gate(h1, mv, query=yc)
    _, a2 = m.byte_memory.apply_dec_gate(h2, mv, query=yc)
    mx.eval(a1, a2)
    skip_leak = float(mx.max(mx.abs(a1 - a2)).item())
    print(f"  causality_leak={leak:.2e} | gate2_skip_leak={skip_leak:.2e}")
    assert leak < 1e-4
    assert skip_leak == 0.0


def test_3_periodic_checkpoint_and_resume_roundtrip():
    print("\n=== M6B TEST 3: Atomic Periodic Checkpoint (--save-every) & --resume Round-Trip ===")
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        shard = tp / "tiny.bin"
        shard.write_bytes(generate_algorithmic_corpus(400, difficulty="train", seed=5))
        out_dir = tp / "run"

        # Phase 1: train 4 steps saving at step 2, then simulate crash by deleting final model.safetensors
        run_training(
            arch="brec",
            preset="tiny",
            train_shard=str(shard),
            val_shard=str(shard),
            out_dir=str(out_dir),
            steps=4,
            batch_size=2,
            peak_lr=1e-3,
            save_every=2,
            eval_every=2,
            log_every=2,
            use_compile=False,
        )
        assert (out_dir / "ckpt_latest.safetensors").exists()
        assert (out_dir / "train_state.json").exists()
        (out_dir / "model.safetensors").unlink()

        # Phase 2: resume from step 4 -> 6
        res = run_training(
            arch="brec",
            preset="tiny",
            train_shard=str(shard),
            val_shard=str(shard),
            out_dir=str(out_dir),
            steps=6,
            batch_size=2,
            peak_lr=1e-3,
            save_every=2,
            eval_every=2,
            log_every=2,
            resume=True,
            use_compile=False,
        )
        assert (out_dir / "model.safetensors").exists()

        # Phase 3: calling resume again after completion skips cleanly
        res_skip = run_training(
            arch="brec",
            preset="tiny",
            train_shard=str(shard),
            val_shard=str(shard),
            out_dir=str(out_dir),
            steps=6,
            batch_size=2,
            resume=True,
            use_compile=False,
        )
        print(f"  resumed_final_bpb={res['final_train_bpb']:.3f} | skip_flag={res_skip.get('resumed_skipped')}")
        assert res_skip.get("resumed_skipped") is True


def test_4_exact_chain_rule_answer_only_bpb():
    print("\n=== M6B TEST 4: Exact Chain-Rule Answer-Only Algo BPB (BReC) ===")
    cfg = get_config("bytehash-v2c-20m")
    cfg.seq_len = 256
    cfg.max_chunks = 64
    m = BReCModel(cfg)
    mx.eval(m.parameters())
    pairs = [
        {"prompt": "S=3; +4 *2 +7 -> ", "answer": "1", "task": 0},
        {"prompt": "ADD 4829 + 7395 = ", "answer": "12224", "task": 1},
    ]
    ans_bpb = eval_algo_answer_bpb(m, "brec", pairs, num_loops=1)
    print(f"  untrained BReC answer-only BPB = {ans_bpb:.4f} (expected ~8.0)")
    assert 6.0 < ans_bpb < 10.5
