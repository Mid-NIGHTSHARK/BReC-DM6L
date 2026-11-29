"""
Unified Crash-Safe MLX Training Harness (Milestone 6B):
  - Periodic atomic checkpointing (--save-every) & seamless --resume (skips finished runs)
  - Exact domain-specific BPT validation for Dense baselines (--val-code-bpt, --val-edu-bpt)
  - Configurable --warmup-frac and --hash-lr-mult with mx.random.state tracked in mx.compile
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map

from .baselines import DenseBPEModel, get_dense_config
from .config import get_config
from .data import ByteShardDataset, TokenShardDataset
from .model import BReCModel


def cosine_lr_schedule(step: int, total_steps: int, peak_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _is_router_2d(path: str, w: mx.array) -> bool:
    return path.startswith("chunker") and w.ndim >= 2


def _is_router_1d(path: str, w: mx.array) -> bool:
    return path.startswith("chunker") and w.ndim < 2


def _is_hash_table(path: str, _w: mx.array) -> bool:
    return path.startswith("byte_memory.tables")


def _is_cp_factor(path: str, _w: mx.array) -> bool:
    return path.startswith("byte_memory.factors")


def _is_1d_or_scalar(_path: str, w: mx.array) -> bool:
    return w.ndim < 2


def make_optimizer(
    arch: str,
    peak_lr: float,
    weight_decay: float,
    router_lr_mult: float = 0.3,
    cp_lr_mult: float = 2.0,
    hash_lr_mult: float = 5.0,
):
    if arch == "brec":
        return optim.MultiOptimizer(
            [
                optim.AdamW(learning_rate=peak_lr * router_lr_mult, betas=[0.9, 0.95], weight_decay=weight_decay),
                optim.AdamW(learning_rate=peak_lr * router_lr_mult, betas=[0.9, 0.95], weight_decay=0.0),
                optim.AdamW(learning_rate=peak_lr * hash_lr_mult, betas=[0.9, 0.95], weight_decay=0.0),
                optim.AdamW(learning_rate=peak_lr * cp_lr_mult, betas=[0.9, 0.95], weight_decay=0.0),
                optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=0.0),
                optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=weight_decay),
            ],
            [_is_router_2d, _is_router_1d, _is_hash_table, _is_cp_factor, _is_1d_or_scalar],
        )
    return optim.MultiOptimizer(
        [
            optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=0.0),
            optim.AdamW(learning_rate=peak_lr, betas=[0.9, 0.95], weight_decay=weight_decay),
        ],
        [_is_1d_or_scalar],
    )


def set_optimizer_lr(
    optimizer,
    arch: str,
    lr: float,
    router_lr_mult: float = 0.3,
    cp_lr_mult: float = 2.0,
    hash_lr_mult: float = 5.0,
) -> None:
    if arch == "brec":
        optimizer.optimizers[0].learning_rate = lr * router_lr_mult
        optimizer.optimizers[1].learning_rate = lr * router_lr_mult
        optimizer.optimizers[2].learning_rate = lr * hash_lr_mult
        optimizer.optimizers[3].learning_rate = lr * cp_lr_mult
        optimizer.optimizers[4].learning_rate = lr
        optimizer.optimizers[5].learning_rate = lr
    else:
        for opt in optimizer.optimizers:
            opt.learning_rate = lr


def _optimizer_state_handles(optimizer, _arch: str = ""):
    if isinstance(optimizer, optim.MultiOptimizer):
        return [opt.state for opt in optimizer.optimizers]
    return [optimizer.state]


def _atomic_save_checkpoint(model: nn.Module, out_path: Path, next_step: int, elapsed_sec: float, last_bpb: float):
    tmp_w = out_path / "ckpt_latest.tmp.safetensors"
    dst_w = out_path / "ckpt_latest.safetensors"
    model.save_weights(str(tmp_w))
    os.replace(tmp_w, dst_w)

    tmp_s = out_path / "train_state.tmp.json"
    dst_s = out_path / "train_state.json"
    tmp_s.write_text(
        json.dumps(
            {"next_step": next_step, "elapsed_sec": round(elapsed_sec, 3), "last_train_bpb": round(last_bpb, 6)},
            indent=2,
        )
    )
    os.replace(tmp_s, dst_s)


def build_compiled_brec_step(
    model: BReCModel,
    optimizer,
    num_loops: int,
    is_soft_mtp: bool,
    grad_clip: float,
    use_compile: bool,
    use_prior: bool = True,
) -> Callable:
    def loss_fn(m: BReCModel, batch: mx.array, prior_w: mx.array):
        return m.compute_loss(
            batch,
            num_loops=num_loops,
            prior_weight=prior_w,
            is_soft_mtp=is_soft_mtp,
            training=True,
            use_prior=use_prior,
        )

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, *_optimizer_state_handles(optimizer, "brec"), mx.random.state]

    def step_fn(batch: mx.array, prior_w: mx.array):
        (loss, metrics), grads = vg(model, batch, prior_w)
        grads, grad_norm = optim.clip_grad_norm(grads, grad_clip)
        optimizer.update(model, grads)
        return loss, metrics["bpb"], metrics["mean_chunk_size"], metrics["overflow_frac"], grad_norm

    if use_compile:
        return mx.compile(step_fn, inputs=state, outputs=state)
    return step_fn


def build_compiled_brec_grad(
    model: BReCModel,
    num_loops: int,
    is_soft_mtp: bool,
    use_compile: bool,
    use_prior: bool = True,
) -> Callable:
    def loss_fn(m: BReCModel, batch: mx.array, prior_w: mx.array):
        return m.compute_loss(
            batch,
            num_loops=num_loops,
            prior_weight=prior_w,
            is_soft_mtp=is_soft_mtp,
            training=True,
            use_prior=use_prior,
        )

    vg = nn.value_and_grad(model, loss_fn)

    def grad_fn(batch: mx.array, prior_w: mx.array):
        (loss, metrics), grads = vg(model, batch, prior_w)
        return loss, metrics["bpb"], metrics["mean_chunk_size"], metrics["overflow_frac"], grads

    if use_compile:
        state = [model.state, mx.random.state]
        return mx.compile(grad_fn, inputs=state, outputs=state)
    return grad_fn


def build_compiled_dense_step(
    model: DenseBPEModel,
    optimizer,
    bytes_per_token: float,
    grad_clip: float,
    use_compile: bool,
    is_soft_mtp: bool = True,
) -> Callable:
    def loss_fn(m: DenseBPEModel, batch: mx.array):
        return m.compute_loss(batch, bytes_per_token=bytes_per_token, is_soft_mtp=is_soft_mtp)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, *_optimizer_state_handles(optimizer, "dense")]

    def step_fn(batch: mx.array):
        (loss, metrics), grads = vg(model, batch)
        grads, grad_norm = optim.clip_grad_norm(grads, grad_clip)
        optimizer.update(model, grads)
        return loss, metrics["bpb"], grad_norm

    if use_compile:
        return mx.compile(step_fn, inputs=state, outputs=state)
    return step_fn


def build_compiled_dense_grad(
    model: DenseBPEModel,
    bytes_per_token: float,
    use_compile: bool,
    is_soft_mtp: bool = True,
) -> Callable:
    def loss_fn(m: DenseBPEModel, batch: mx.array):
        return m.compute_loss(batch, bytes_per_token=bytes_per_token, is_soft_mtp=is_soft_mtp)

    vg = nn.value_and_grad(model, loss_fn)

    def grad_fn(batch: mx.array):
        (loss, metrics), grads = vg(model, batch)
        return loss, metrics["bpb"], grads

    if use_compile:
        state = [model.state]
        return mx.compile(grad_fn, inputs=state, outputs=state)
    return grad_fn


def evaluate_bpb(
    model,
    arch: str,
    val_ds,
    batch_size: int,
    max_batches: int = 16,
    eval_loops: int = 4,
    bytes_per_token: float = 4.0,
) -> float:
    bpbs = []
    for batch in val_ds.iter_eval_batches(batch_size, max_batches=max_batches):
        if arch == "brec":
            _, m = model.compute_loss(batch, num_loops=eval_loops, prior_weight=0.0, training=False, use_prior=False)
        else:
            _, m = model.compute_loss(batch, bytes_per_token=bytes_per_token)
        mx.eval(m["bpb"])
        bpbs.append(float(m["bpb"].item()))
    return sum(bpbs) / max(1, len(bpbs))


def run_training(
    arch: str,
    preset: str,
    train_shard: str,
    val_shard: Optional[str],
    out_dir: str,
    val_edu_shard: Optional[str] = None,
    steps: int = 500,
    batch_size: int = 8,
    grad_accum: int = 1,
    peak_lr: float = 6e-4,
    warmup_frac: float = 0.05,
    hash_lr_mult: float = 5.0,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    prior_warmup_frac: float = 0.15,
    prior_max_weight: float = 1.0,
    is_soft_mtp: bool = True,
    plain_loop: bool = False,
    fixed_loops: Optional[int] = None,
    seq_len_override: Optional[int] = None,
    vocab_size_override: Optional[int] = None,
    soft_mtp_k_override: Optional[int] = None,
    benice_steps: int = 0,
    use_bf16: bool = False,
    use_compile: bool = True,
    bytes_per_token: float = 4.0,
    val_code_bpt: Optional[float] = None,
    val_edu_bpt: Optional[float] = None,
    log_every: int = 20,
    eval_every: int = 100,
    save_every: int = 0,
    resume: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / "metrics.jsonl"
    final_ckpt = out_path / "model.safetensors"

    # Skip cleanly if already completed and --resume is enabled
    if resume and final_ckpt.exists() and (out_path / "run_meta.json").exists():
        print(f"[RESUME] {out_dir} already has completed model.safetensors — skipping training.")
        return {
            "arch": arch,
            "preset": preset,
            "resumed_skipped": True,
            "checkpoint": str(final_ckpt),
        }

    start_step = 0
    prev_elapsed = 0.0
    last_bpb = 0.0
    ckpt_latest = out_path / "ckpt_latest.safetensors"
    state_file = out_path / "train_state.json"
    if resume and ckpt_latest.exists() and state_file.exists():
        st = json.loads(state_file.read_text())
        start_step = int(st.get("next_step", 0))
        prev_elapsed = float(st.get("elapsed_sec", 0.0))
        last_bpb = float(st.get("last_train_bpb", 0.0))
        print(f"[RESUME] Reloading {ckpt_latest} at step {start_step}/{steps} (prev_elapsed={prev_elapsed:.1f}s)")

    mx.random.seed(seed + start_step)
    eff_val_code_bpt = float(val_code_bpt) if val_code_bpt is not None else float(bytes_per_token)
    eff_val_edu_bpt = float(val_edu_bpt) if val_edu_bpt is not None else float(bytes_per_token)

    if arch == "brec":
        cfg = get_config(preset)
        if plain_loop:
            cfg.use_parcae_arloop = False
        if seq_len_override is not None:
            cfg.seq_len = int(seq_len_override)
        if fixed_loops is not None:
            cfg.train_depths = (int(fixed_loops),)
            cfg.default_eval_depth = int(fixed_loops)
        if soft_mtp_k_override is not None:
            cfg.mtp_heads = int(soft_mtp_k_override)
        model = BReCModel(cfg)
        train_ds = ByteShardDataset(train_shard, cfg.seq_len, seed=seed + start_step)
        val_ds = ByteShardDataset(val_shard, cfg.seq_len, seed=seed + 1) if val_shard else None
        val_edu_ds = ByteShardDataset(val_edu_shard, cfg.seq_len, seed=seed + 2) if val_edu_shard else None
        bytes_per_step = batch_size * grad_accum * cfg.seq_len
        active_per_byte = model.estimate_active_params_per_byte()
    else:
        cfg = get_dense_config(preset)
        if seq_len_override is not None:
            cfg.seq_len = int(seq_len_override)
        if vocab_size_override is not None:
            cfg.vocab_size = int(vocab_size_override)
        if soft_mtp_k_override is not None:
            cfg.mtp_heads = int(soft_mtp_k_override)
        model = DenseBPEModel(cfg)
        train_ds = TokenShardDataset(train_shard, cfg.seq_len, bytes_per_token=bytes_per_token, seed=seed + start_step)
        val_ds = (
            TokenShardDataset(val_shard, cfg.seq_len, bytes_per_token=eff_val_code_bpt, seed=seed + 1)
            if val_shard
            else None
        )
        val_edu_ds = (
            TokenShardDataset(val_edu_shard, cfg.seq_len, bytes_per_token=eff_val_edu_bpt, seed=seed + 2)
            if val_edu_shard
            else None
        )
        bytes_per_step = int(batch_size * grad_accum * cfg.seq_len * bytes_per_token)
        active_per_byte = model.estimate_active_params_per_byte(bytes_per_token=bytes_per_token)

    if use_bf16:
        model.set_dtype(mx.bfloat16)
    if start_step > 0 and ckpt_latest.exists():
        model.load_weights(str(ckpt_latest))
    mx.eval(model.parameters())

    run_meta = {
        "arch": arch,
        "preset": preset,
        "seq_len": cfg.seq_len,
        "vocab_size": cfg.vocab_size,
        "mtp_heads": cfg.mtp_heads,
        "fixed_loops": fixed_loops,
        "plain_loop": plain_loop,
        "is_soft_mtp": is_soft_mtp,
        "warmup_frac": warmup_frac,
        "hash_lr_mult": hash_lr_mult,
        "prior_warmup_frac": prior_warmup_frac,
        "prior_max_weight": prior_max_weight,
        "benice_steps": benice_steps,
        "use_bf16": use_bf16,
        "bytes_per_token": bytes_per_token,
        "val_code_bpt": eff_val_code_bpt,
        "val_edu_bpt": eff_val_edu_bpt,
        "active_params_per_byte": active_per_byte,
        "params": model.count_parameters(),
    }
    (out_path / "run_meta.json").write_text(json.dumps(run_meta, indent=2))

    optimizer = make_optimizer(arch, peak_lr, weight_decay, hash_lr_mult=hash_lr_mult)
    warmup_steps = max(1, int(steps * warmup_frac))
    prior_steps = int(steps * prior_warmup_frac)
    use_prior_graph = (prior_steps > 0) and (prior_max_weight > 0.0)

    compiled_brec: Dict[int, Callable] = {}
    compiled_dense: Optional[Callable] = None
    if arch == "dense":
        compiled_dense = (
            build_compiled_dense_step(model, optimizer, bytes_per_token, grad_clip, use_compile, is_soft_mtp=is_soft_mtp)
            if grad_accum == 1
            else build_compiled_dense_grad(model, bytes_per_token, use_compile, is_soft_mtp=is_soft_mtp)
        )

    mx.reset_peak_memory()
    t_start = time.perf_counter()
    last_val_bpb = None
    depths = cfg.train_depths if arch == "brec" else (1,)
    eval_R = cfg.default_eval_depth if arch == "brec" else 1
    opt_handles = _optimizer_state_handles(optimizer, arch)
    inv_accum = 1.0 / float(grad_accum)
    log_mode = "a" if (start_step > 0 and log_file.exists()) else "w"

    with open(log_file, log_mode) as lf:
        for step in range(start_step, steps):
            lr = cosine_lr_schedule(step, steps, peak_lr, warmup_steps)
            set_optimizer_lr(optimizer, arch, lr, hash_lr_mult=hash_lr_mult)

            if arch == "brec":
                R = depths[step % len(depths)]
                pw_val = (
                    prior_max_weight * max(0.0, 1.0 - float(step) / float(max(1, prior_steps)))
                    if (use_prior_graph and step < prior_steps)
                    else 0.0
                )
                pw_arr = mx.array(pw_val, dtype=mx.float32)

                if R not in compiled_brec:
                    compiled_brec[R] = (
                        build_compiled_brec_step(
                            model, optimizer, R, is_soft_mtp, grad_clip, use_compile, use_prior=use_prior_graph
                        )
                        if grad_accum == 1
                        else build_compiled_brec_grad(
                            model, R, is_soft_mtp, use_compile, use_prior=use_prior_graph
                        )
                    )

                if grad_accum == 1:
                    batch = train_ds.sample_batch(batch_size)
                    loss, bpb, chunk_sz, overflow, gnorm = compiled_brec[R](batch, pw_arr)
                    mx.eval(model.state, *opt_handles, mx.random.state, loss, bpb, chunk_sz, overflow, gnorm)
                else:
                    acc_grads = None
                    loss_acc = bpb_acc = csz_acc = ovf_acc = 0.0
                    for _ in range(grad_accum):
                        batch = train_ds.sample_batch(batch_size)
                        l_m, b_m, c_m, o_m, g_m = compiled_brec[R](batch, pw_arr)
                        acc_grads = g_m if acc_grads is None else tree_map(mx.add, acc_grads, g_m)
                        mx.eval(model.state, mx.random.state, acc_grads, l_m, b_m, c_m, o_m)
                        loss_acc += float(l_m.item())
                        bpb_acc += float(b_m.item())
                        csz_acc += float(c_m.item())
                        ovf_acc += float(o_m.item())
                    acc_grads = tree_map(lambda g: g * inv_accum, acc_grads)
                    acc_grads, gnorm = optim.clip_grad_norm(acc_grads, grad_clip)
                    optimizer.update(model, acc_grads)
                    mx.eval(model.state, *opt_handles, gnorm)
                    loss = mx.array(loss_acc * inv_accum)
                    bpb = mx.array(bpb_acc * inv_accum)
                    chunk_sz = mx.array(csz_acc * inv_accum)
                    overflow = mx.array(ovf_acc * inv_accum)

                last_bpb = float(bpb.item())
                rec = {
                    "step": step,
                    "phase": "pretrain",
                    "lr": lr,
                    "R": R,
                    "loss": float(loss.item()),
                    "train_bpb": last_bpb,
                    "chunk_sz": float(chunk_sz.item()),
                    "overflow": float(overflow.item()),
                    "grad_norm": float(gnorm.item()),
                }
            else:
                if grad_accum == 1:
                    batch = train_ds.sample_batch(batch_size)
                    loss, bpb, gnorm = compiled_dense(batch)
                    mx.eval(model.state, *opt_handles, loss, bpb, gnorm)
                else:
                    acc_grads = None
                    loss_acc = bpb_acc = 0.0
                    for _ in range(grad_accum):
                        batch = train_ds.sample_batch(batch_size)
                        l_m, b_m, g_m = compiled_dense(batch)
                        acc_grads = g_m if acc_grads is None else tree_map(mx.add, acc_grads, g_m)
                        mx.eval(model.state, acc_grads, l_m, b_m)
                        loss_acc += float(l_m.item())
                        bpb_acc += float(b_m.item())
                    acc_grads = tree_map(lambda g: g * inv_accum, acc_grads)
                    acc_grads, gnorm = optim.clip_grad_norm(acc_grads, grad_clip)
                    optimizer.update(model, acc_grads)
                    mx.eval(model.state, *opt_handles, gnorm)
                    loss = mx.array(loss_acc * inv_accum)
                    bpb = mx.array(bpb_acc * inv_accum)

                last_bpb = float(bpb.item())
                rec = {
                    "step": step,
                    "phase": "pretrain",
                    "lr": lr,
                    "loss": float(loss.item()),
                    "train_bpb": last_bpb,
                    "grad_norm": float(gnorm.item()),
                }

            should_eval = ((val_ds is not None) or (val_edu_ds is not None)) and (
                ((step + 1) % eval_every == 0) or (step == steps - 1)
            )
            if (step % log_every == 0) or should_eval:
                elapsed = max(1e-6, prev_elapsed + (time.perf_counter() - t_start))
                rec["bytes_seen"] = (step + 1) * bytes_per_step
                rec["bytes_per_sec"] = rec["bytes_seen"] / elapsed
                rec["peak_gb"] = mx.get_peak_memory() / (1024 ** 3)
                if should_eval:
                    if val_ds is not None:
                        last_val_bpb = evaluate_bpb(
                            model,
                            arch,
                            val_ds,
                            batch_size=min(batch_size, 4),
                            eval_loops=eval_R,
                            bytes_per_token=eff_val_code_bpt,
                        )
                        rec["val_bpb"] = last_val_bpb
                    if val_edu_ds is not None:
                        rec["val_edu_bpb"] = evaluate_bpb(
                            model,
                            arch,
                            val_edu_ds,
                            batch_size=min(batch_size, 4),
                            eval_loops=eval_R,
                            bytes_per_token=eff_val_edu_bpt,
                        )
                lf.write(json.dumps(rec) + "\n")
                lf.flush()

            if save_every > 0 and ((step + 1) % save_every == 0) and (step + 1 < steps):
                elapsed = prev_elapsed + (time.perf_counter() - t_start)
                _atomic_save_checkpoint(model, out_path, step + 1, elapsed, last_bpb)

        if arch == "brec" and benice_steps > 0:
            model.save_weights(str(out_path / "model_pre_benice.safetensors"))
            set_optimizer_lr(optimizer, arch, peak_lr * 0.15, hash_lr_mult=hash_lr_mult)
            bn_bs = min(batch_size, 4)

            def benice_loss_fn(m: BReCModel, b: mx.array):
                return m.compute_benice_loss(b, num_loops=cfg.default_eval_depth, is_soft_mtp=is_soft_mtp)

            vg_bn = nn.value_and_grad(model, benice_loss_fn)
            for bstep in range(benice_steps):
                batch = train_ds.sample_batch(bn_bs)
                (bloss, bm), bgrads = vg_bn(model, batch)
                bgrads, _ = optim.clip_grad_norm(bgrads, grad_clip)
                optimizer.update(model, bgrads)
                mx.eval(model.state, *opt_handles, bloss, bm["shared_kv_bpb"])
                lf.write(
                    json.dumps(
                        {
                            "step": steps + bstep,
                            "phase": "benice",
                            "bpb": float(bm["bpb"].item()),
                            "shared_kv_bpb": float(bm["shared_kv_bpb"].item()),
                        }
                    )
                    + "\n"
                )

    model.save_weights(str(final_ckpt))
    total_time = max(1e-6, prev_elapsed + (time.perf_counter() - t_start))
    if save_every > 0:
        _atomic_save_checkpoint(model, out_path, steps, total_time, last_bpb)
    return {
        "arch": arch,
        "preset": preset,
        "use_bf16": use_bf16,
        "final_train_bpb": last_bpb,
        "final_val_bpb": last_val_bpb,
        "peak_gb": mx.get_peak_memory() / (1024 ** 3),
        "avg_bytes_per_sec": (steps * bytes_per_step) / total_time,
        "total_sec": round(total_time, 1),
        "checkpoint": str(final_ckpt),
    }


def main():
    p = argparse.ArgumentParser(description="Train BReC / ByteHash-HNet / Dense BPE Baseline in MLX")
    p.add_argument("--arch", choices=["brec", "dense"], required=True)
    p.add_argument("--preset", type=str, required=True)
    p.add_argument("--train-shard", type=str, required=True)
    p.add_argument("--val-shard", type=str, default=None)
    p.add_argument("--val-edu-shard", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--hash-lr-mult", type=float, default=5.0)
    p.add_argument("--prior-warmup-frac", type=float, default=0.15)
    p.add_argument("--prior-max-weight", type=float, default=1.0)
    p.add_argument("--no-soft-mtp", action="store_true")
    p.add_argument("--plain-loop", action="store_true")
    p.add_argument("--fixed-loops", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--soft-mtp-k", type=int, default=None)
    p.add_argument("--benice-steps", type=int, default=0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--bytes-per-token", type=float, default=4.0)
    p.add_argument("--val-code-bpt", type=float, default=None)
    p.add_argument("--val-edu-bpt", type=float, default=None)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    use_bf16 = bool(args.bf16) and (not bool(args.no_bf16))

    summary = run_training(
        arch=args.arch,
        preset=args.preset,
        train_shard=args.train_shard,
        val_shard=args.val_shard,
        val_edu_shard=args.val_edu_shard,
        out_dir=args.out_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        peak_lr=args.lr,
        warmup_frac=args.warmup_frac,
        hash_lr_mult=args.hash_lr_mult,
        prior_warmup_frac=args.prior_warmup_frac,
        prior_max_weight=args.prior_max_weight,
        is_soft_mtp=not args.no_soft_mtp,
        plain_loop=args.plain_loop,
        fixed_loops=args.fixed_loops,
        seq_len_override=args.seq_len,
        vocab_size_override=args.vocab_size,
        soft_mtp_k_override=args.soft_mtp_k,
        benice_steps=args.benice_steps,
        use_bf16=use_bf16,
        use_compile=not args.no_compile,
        bytes_per_token=args.bytes_per_token,
        val_code_bpt=args.val_code_bpt,
        val_edu_bpt=args.val_edu_bpt,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        resume=args.resume,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
