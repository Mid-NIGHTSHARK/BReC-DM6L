"""
Milestone 7D: BReC-v3.2 (PatchByte-v3) Exact 50.33 MB Controlled Race on M4 Max.
  - Built-in 5-second step timing breakdown (loader vs c_grad vs c_apply) so throughput is 100% transparent.
  - Clean code-morphology + per-digit patching, direct full-rank slot unpacker, fast d_loc=192 MicroDec,
    and Core-Conditioned 3/4-Byte Decoder Prefix Hash.
  - Full 4.19 MB val_edu & val_code eval + ZERO_CORE / ZERO_ENC_HASH / ZERO_DEC_HASH X-Ray + 200 ID / 200 OOD Algo.
"""
import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.eval import TASK_NAMES
from brec.patchbyte import (
    PAD_BYTE,
    PatchByteModel,
    get_patchbyte_config,
    pack_bytes_to_patches,
)


def make_patch_stream_windows(
    raw: bytes, seq_patches: int, p_max: int, split_digits: bool, code_delims: bool
) -> Tuple[np.ndarray, int]:
    patches, _, _, _, _ = pack_bytes_to_patches(
        raw,
        max_patches=None,
        p_max=p_max,
        include_tail=False,
        split_digits=split_digits,
        code_delims=code_delims,
    )
    n_seq = len(patches) // seq_patches
    arr = patches[: n_seq * seq_patches].reshape(n_seq, seq_patches, p_max)
    eval_bytes = int(np.sum(arr[:, 1:, :] < PAD_BYTE))
    return arr, eval_bytes


class RandomPatchLoader:
    def __init__(
        self,
        byte_path: str,
        seq_patches: int = 448,
        p_max: int = 8,
        split_digits: bool = True,
        code_delims: bool = True,
        seed: int = 42,
    ):
        self.raw = Path(byte_path).read_bytes()
        self.n_total = len(self.raw)
        self.seq_patches = seq_patches
        self.p_max = p_max
        self.split_digits = split_digits
        self.code_delims = code_delims
        self.max_slice = seq_patches * p_max
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> Tuple[mx.array, int]:
        seqs = np.empty((batch_size, self.seq_patches, self.p_max), dtype=np.uint16)
        offsets = self.rng.integers(0, self.n_total - self.max_slice - 256, size=batch_size)
        total_bytes = 0
        for i, pos in enumerate(offsets):
            p0 = int(pos)
            nl = self.raw.find(b"\n", p0, p0 + 128)
            if nl != -1:
                p0 = nl + 1
            chunk = self.raw[p0 : p0 + self.max_slice]
            p_arr, consumed, _, _, _ = pack_bytes_to_patches(
                chunk,
                max_patches=self.seq_patches,
                p_max=self.p_max,
                split_digits=self.split_digits,
                code_delims=self.code_delims,
            )
            seqs[i] = p_arr
            total_bytes += consumed
        return mx.array(seqs, dtype=mx.int32), total_bytes


def eval_full_shard(
    model: PatchByteModel,
    windows: np.ndarray,
    batch_size: int = 8,
    zero_core: bool = False,
    zero_hash: bool = False,
    zero_dec_hash: bool = False,
) -> Dict[str, float]:
    n_seq = len(windows)
    n_batches = n_seq // batch_size
    cum_nll = 0.0
    cum_bytes = 0.0
    cum_eg = 0.0
    cum_dg = 0.0
    bpb_64 = None
    t0 = time.perf_counter()

    for bi in range(n_batches):
        x = mx.array(windows[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        _, bpb, nb, eg, dg = model.compute_loss(
            x,
            skip_first_patch=True,
            zero_core=zero_core,
            zero_hash=zero_hash,
            zero_dec_hash=zero_dec_hash,
            include_aux=False,
        )
        mx.eval(bpb, nb, eg, dg)
        b_cnt = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * b_cnt
        cum_bytes += b_cnt
        cum_eg += float(eg.item())
        cum_dg += float(dg.item())
        if (bi + 1) * batch_size == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    dt = max(1e-6, time.perf_counter() - t0)
    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    return {
        "full_bpb": round(full_bpb, 4),
        "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4),
        "seqs": float(n_batches * batch_size),
        "bytes_eval": float(cum_bytes),
        "mean_bytes_per_patch": round(cum_bytes / max(1.0, n_batches * batch_size * (windows.shape[1] - 1)), 3),
        "enc_gate_mean": round(cum_eg / max(1, n_batches), 4),
        "dec_gate_mean": round(cum_dg / max(1, n_batches), 4),
        "eval_bps": round(cum_bytes / dt, 0),
    }


def eval_algo(model: PatchByteModel, data_dir: Path, split_name: str, max_samples: int = 200) -> Dict[str, object]:
    pairs = json.loads((data_dir / f"{split_name}.json").read_text())[:max_samples]
    correct = 0
    per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}
    total_nll = 0.0
    total_ans_bytes = 0

    for item in pairs:
        prompt = item["prompt"]
        ans = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        per_task[t_name]["total"] += 1

        pred, _ = model.generate(prompt, max_new_bytes=16, temperature=0.0, stop_char="\n")
        if pred.strip() == ans:
            correct += 1
            per_task[t_name]["correct"] += 1

        p_raw = ("\n" + prompt).encode("utf-8")
        a_raw = (ans + "\n").encode("utf-8")
        full_raw = p_raw + a_raw
        p_arr, _, _, _, _ = pack_bytes_to_patches(
            full_raw,
            p_max=model.p_max,
            include_tail=True,
            split_digits=model.cfg.split_digits,
            code_delims=model.cfg.code_delims,
        )
        x = mx.array(p_arr, dtype=mx.int32)[None, :, :]
        logits = model(x)[0]
        mask = (x[0] < 256).astype(mx.float32)
        safe_tgt = mx.where(x[0] < 256, x[0], 0)
        ce = nn.losses.cross_entropy(logits, safe_tgt, reduction="none").astype(mx.float32)
        mx.eval(ce, mask)
        valid_ce = np.asarray(ce).reshape(-1)[np.asarray(mask).reshape(-1) > 0.5]
        total_nll += float(np.sum(valid_ce[-len(a_raw) :]))
        total_ans_bytes += len(a_raw)

    n = max(1, len(pairs))
    return {
        "exact_match": round(correct / n, 4),
        "answer_bpb": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
        "correct": correct,
        "total": len(pairs),
        "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
    }


def build_optimizer(
    peak_lr: float, total_steps: int, warmup_steps: int, has_hash: bool, hash_lr_mult: float = 2.5
) -> Tuple[optim.Optimizer, optim.Optimizer]:
    main_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
        ],
        [warmup_steps],
    )
    opt_main = optim.AdamW(learning_rate=main_sched, betas=[0.9, 0.95], weight_decay=0.1)
    if not has_hash:
        return opt_main, opt_main

    hash_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr * hash_lr_mult, warmup_steps),
            optim.cosine_decay(
                peak_lr * hash_lr_mult, max(1, total_steps - warmup_steps), peak_lr * hash_lr_mult * 0.1
            ),
        ],
        [warmup_steps],
    )
    opt_hash = optim.AdamW(learning_rate=hash_sched, betas=[0.9, 0.95], weight_decay=0.0)
    multi = optim.MultiOptimizer([opt_hash, opt_main], [lambda k, _: "hash_emb" in k])
    return multi, opt_main


def make_compiled_accum_trainer(model: PatchByteModel, opt: optim.Optimizer, lr_owner: optim.Optimizer):
    def loss_only(m, x):
        loss, bpb, _, eg, dg = m.compute_loss(x, skip_first_patch=True, include_aux=True)
        return loss, bpb, eg, dg

    vg = nn.value_and_grad(model, loss_only)

    def micro_grad_fn(x: mx.array):
        (loss, bpb, eg, dg), grads = vg(model, x)
        return loss, bpb, eg, dg, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, lr_owner.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return c_grad, c_apply


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", type=str, default="patchbyte-v3-15m")
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m7d_v32_patchbyte_v3_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())

    cfg = get_patchbyte_config(args.preset)
    model = PatchByteModel(cfg)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    print("====================================================================================")
    print(
        f"MILESTONE 7D: BReC-v3.2 ({cfg.name}) | Total={pc['total']/1e6:.2f}M "
        f"(ActiveNeural={pc['active_neural']/1e6:.2f}M | SparseHash={pc['sparse_hash']/1e6:.2f}M "
        f"[enc={pc['enc_hash']/1e6:.2f}M, dec={pc['dec_hash']/1e6:.2f}M] | "
        f"Enc={pc['encoder_dense']/1e6:.2f}M | Core8L={pc['core']/1e6:.2f}M | Unpack={pc['unpacker']/1e6:.2f}M | MicroDec={pc['micro_decoder']/1e6:.2f}M)"
    )
    print("====================================================================================")

    print("Packing 100% validation shards (4.19 MB val_edu & 4.19 MB val_code)...")
    t_pk = time.perf_counter()
    val_edu_win, val_edu_b = make_patch_stream_windows(
        Path(meta["shards"]["val_edu"]["byte_path"]).read_bytes(),
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
    )
    val_code_win, val_code_b = make_patch_stream_windows(
        Path(meta["shards"]["val_code"]["byte_path"]).read_bytes(),
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
    )
    print(
        f"  Packed in {time.perf_counter()-t_pk:.2f}s | "
        f"val_edu: {len(val_edu_win)} seqs ({val_edu_b/1e6:.2f} MB, {val_edu_b/(len(val_edu_win)*(cfg.seq_patches-1)):.2f} B/patch) | "
        f"val_code: {len(val_code_win)} seqs ({val_code_b/1e6:.2f} MB, {val_code_b/(len(val_code_win)*(cfg.seq_patches-1)):.2f} B/patch)"
    )

    loader = RandomPatchLoader(
        meta["shards"]["train"]["byte_path"],
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
        seed=args.seed,
    )
    _, probe_bytes = loader.next_batch(256)
    mean_b_per_seq = probe_bytes / 256.0
    eff_bytes_per_step = mean_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = RandomPatchLoader(
        meta["shards"]["train"]["byte_path"],
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
        seed=args.seed,
    )
    print(
        f"  Balanced train probe (256 seqs): {mean_b_per_seq/cfg.seq_patches:.2f} B/patch ({mean_b_per_seq:.0f} B/seq) | "
        f"eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 separated) | "
        f"target={target_bytes/1e6:.2f} MB => {total_steps} steps (warmup={warmup_steps})"
    )

    has_hash = cfg.use_patch_hash or cfg.use_dec_prefix_hash
    opt, lr_owner = build_optimizer(args.peak_lr, total_steps, warmup_steps, has_hash, hash_lr_mult=2.5)
    c_grad, c_apply = make_compiled_accum_trainer(model, opt, lr_owner)

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    t_load_acc = 0.0
    t_grad_acc = 0.0
    t_apply_acc = 0.0
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        tl0 = time.perf_counter()
        x0, b0 = loader.next_batch(args.micro_batch)
        tl1 = time.perf_counter()
        l0, bp0, eg0, dg0, g0 = c_grad(x0)
        mx.eval(l0, bp0, eg0, dg0, g0)
        tg1 = time.perf_counter()

        x1, b1 = loader.next_batch(args.micro_batch)
        tl2 = time.perf_counter()
        l1, bp1, eg1, dg1, g1 = c_grad(x1)
        mx.eval(l1, bp1, eg1, dg1, g1)
        tg2 = time.perf_counter()

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        ta2 = time.perf_counter()

        if step > 0:
            t_load_acc += (tl1 - tl0) + (tl2 - tg1)
            t_grad_acc += (tg1 - tl1) + (tg2 - tl2)
            t_apply_acc += ta2 - tg2
        bytes_seen += b0 + b1

        if step == 20:
            n_p = 20.0
            print(
                f"  [PROFILE steps 1..20] loader={1000*t_load_acc/n_p:.1f}ms | "
                f"2x_c_grad={1000*t_grad_acc/n_p:.1f}ms | c_apply={1000*t_apply_acc/n_p:.1f}ms"
            )

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb_val = 0.5 * (float(bp0.item()) + float(bp1.item()))
            eg_val = 0.5 * (float(eg0.item()) + float(eg1.item()))
            dg_val = 0.5 * (float(dg0.item()) + float(dg1.item()))
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb_val, 4),
                "enc_gate": round(eg_val, 3),
                "dec_gate": round(dg_val, 3),
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                if step == total_steps - 1:
                    ve = eval_full_shard(model, val_edu_win, batch_size=8)
                    vc = eval_full_shard(model, val_code_win, batch_size=8)
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_edu_64"] = ve["bpb_64_seqs"]
                    rec["val_code_full"] = vc["full_bpb"]
                    rec["val_code_64"] = vc["bpb_64_seqs"]
                else:
                    ve = eval_full_shard(model, val_edu_win[:64], batch_size=8)
                    vc = eval_full_shard(model, val_code_win[:64], batch_size=8)
                    rec["val_edu_64"] = ve["full_bpb"]
                    rec["val_code_64"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"g=({eg_val:.2f}/{dg_val:.2f}) | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | g=({eg_val:.2f}/{dg_val:.2f}) | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n====================================================================================")
    print("FINAL FULL-SHARD 4.19 MB EVAL + X-RAY ABLATIONS + 200 ID / 200 OOD ALGO + DEMOS")
    print("====================================================================================")
    ve_final = eval_full_shard(model, val_edu_win, batch_size=8)
    vc_final = eval_full_shard(model, val_code_win, batch_size=8)
    ve_zc = eval_full_shard(model, val_edu_win[:32], batch_size=8, zero_core=True)
    vc_zc = eval_full_shard(model, val_code_win[:32], batch_size=8, zero_core=True)
    ve_zeh = eval_full_shard(model, val_edu_win[:32], batch_size=8, zero_hash=True)
    vc_zeh = eval_full_shard(model, val_code_win[:32], batch_size=8, zero_hash=True)
    ve_zdh = eval_full_shard(model, val_edu_win[:32], batch_size=8, zero_dec_hash=True)
    vc_zdh = eval_full_shard(model, val_code_win[:32], batch_size=8, zero_dec_hash=True)
    algo_id = eval_algo(model, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo(model, data_dir, "eval_algo_ood", max_samples=200)

    print(
        f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64_seqs={ve_final['bpb_64_seqs']:.4f} "
        f"| g=({ve_final['enc_gate_mean']:.2f}/{ve_final['dec_gate_mean']:.2f}) "
        f"| 0_EH={ve_zeh['full_bpb']:.4f} | 0_DH={ve_zdh['full_bpb']:.4f} | 0_CORE={ve_zc['full_bpb']:.4f} "
        f"| {ve_final['mean_bytes_per_patch']:.2f} B/p"
    )
    print(
        f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64_seqs={vc_final['bpb_64_seqs']:.4f} "
        f"| g=({vc_final['enc_gate_mean']:.2f}/{vc_final['dec_gate_mean']:.2f}) "
        f"| 0_EH={vc_zeh['full_bpb']:.4f} | 0_DH={vc_zdh['full_bpb']:.4f} | 0_CORE={vc_zc['full_bpb']:.4f} "
        f"| {vc_final['mean_bytes_per_patch']:.2f} B/p"
    )
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that "),
        ("english_2", "In modern computer architecture, memory bandwidth "),
        ("python", "def fibonacci(n):\n    if "),
        ("python_2", "def binary_search(arr, target):\n    left, right = "),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + Native Bytes/Core-Call:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, st = model.generate(pr, max_new_bytes=128, temperature=0.7, top_p=0.9)
        demos[tag] = {"text": txt, "stats": st}
        print(f"    [{tag:9s} | {st['bytes_per_core_call']:.2f} B/core_call]: {txt.replace(chr(10), '\\n')}")

    mean_bpp = 0.5 * (ve_final["mean_bytes_per_patch"] + vc_final["mean_bytes_per_patch"])
    act_per_byte = ((pc["encoder_dense"] + pc["core"] + pc["unpacker"]) / max(1.0, mean_bpp) + pc["micro_decoder"]) / 1e6

    print("\n====================================================================================")
    print("50.3 MB CONTROLLED SCORECARD: PatchByte-v3 vs V3-1, R4c (19.0M), & B0 (19.2M)")
    print("====================================================================================")
    print(f"  {'Model @ 50.3 MB Exact Byte Parity':36s} | {'Neural':>6s} | {'Act/B':>5s} | {'RAM GB':>6s} | {'Speed B/s':>10s} | {'Code64':>6s} | {'Edu64':>6s} | {'CodeFull':>8s} | {'EduFull':>7s}")
    print("  " + "-" * 114)
    print(f"  {'B0: Base-Fair-20M (8L, 16k BPE)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'3.99':>6s} | {'110,538':>10s} | {'1.5060':>6s} | {'1.7960':>6s} | {'(250M:.93)':>8s} | {'(1.47)':>7s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Core)':36s} | {'15.49M':>6s} | {'6.27M':>5s} | {'4.43':>6s} | {'108,037':>10s} | {'1.7037':>6s} | {'1.8520':>6s} | {'(250M:1.28)':>8s} | {'(1.70)':>7s}")
    print(f"  {'V3-0: PatchByte-11M (linear enc)':36s} | {'11.39M':>6s} | {'2.98M':>5s} | {'3.22':>6s} | {'224,781':>10s} | {'2.2874':>6s} | {'2.0031':>6s} | {'2.1024':>8s} | {'2.0697':>7s}")
    print(f"  {'V3-1: PatchByte-v2 (PatchHash+128b)':36s} | {'12.72M':>6s} | {'3.99M':>5s} | {'2.83':>6s} | {'101,658':>10s} | {'2.0813':>6s} | {'1.8775':>6s} | {'1.9572':>8s} | {'1.9480':>7s}")
    print(
        f"  {'V3-2: PatchByte-v3 (CodeMorph+DH)':36s} | {pc['active_neural']/1e6:5.2f}M | {act_per_byte:4.2f}M | "
        f"{peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['bpb_64_seqs']:6.4f} | {ve_final['bpb_64_seqs']:6.4f} | "
        f"{vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f}"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "act_m_per_byte": round(act_per_byte, 3),
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb": round(peak_gb, 3),
        "val_edu": ve_final,
        "val_code": vc_final,
        "zero_core_edu": ve_zc["full_bpb"],
        "zero_core_code": vc_zc["full_bpb"],
        "zero_enc_hash_edu": ve_zeh["full_bpb"],
        "zero_enc_hash_code": vc_zeh["full_bpb"],
        "zero_dec_hash_edu": ve_zdh["full_bpb"],
        "zero_dec_hash_code": vc_zdh["full_bpb"],
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
    }
    (out_dir / "summary_m7d.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
