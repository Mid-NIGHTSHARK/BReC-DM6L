"""
Reusable, Crash-Proof True FP32-Master + BF16-Compute Resumable AMP Trainer for Apple MLX:
  - Keeps master weights and NorMuon/AdamW optimizer states strictly in FP32 (zero rounding stall).
  - Runs forward/backward compute in BF16 (~50% lower peak RAM & faster Metal matmuls).
  - Enforces assert_no_zero_dim_params() before compilation so MLX 0-dim BF16 bugs can never recur.
  - Supports bit-exact resumable checkpointing (master_weights + opt_state + RNG state + step).
"""
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.normuon import NorMuon


def to_bf16(tree):
    return tree_map(lambda a: a.astype(mx.bfloat16) if isinstance(a, mx.array) and a.dtype == mx.float32 else a, tree)


def to_fp32(tree):
    return tree_map(lambda a: a.astype(mx.float32) if isinstance(a, mx.array) and a.dtype == mx.bfloat16 else a, tree)


def make_cosine_schedules(
    peak_lr: float, adam_lr: float, total_steps: int, warmup_steps: int, min_ratio: float = 0.05
):
    decay_steps = max(1, total_steps - warmup_steps)
    muon_s = optim.join_schedules(
        [optim.linear_schedule(1e-6, peak_lr, warmup_steps), optim.cosine_decay(peak_lr, decay_steps, peak_lr * min_ratio)],
        [warmup_steps],
    )
    adam_s = optim.join_schedules(
        [optim.linear_schedule(1e-6, adam_lr, warmup_steps), optim.cosine_decay(adam_lr, decay_steps, adam_lr * min_ratio)],
        [warmup_steps],
    )
    return muon_s, adam_s


def make_v13_normuon_filter(vocab_size: int) -> Callable[[str, Any], bool]:
    """Routes strictly 2D hidden matrices (never embeddings, Canon convs, sinks, or 1D params) to NorMuon."""
    def _is_2d_hidden(path: str, p: Any) -> bool:
        if not isinstance(p, mx.array) or p.ndim != 2:
            return False
        if max(p.shape) >= vocab_size:
            return False
        low = path.lower()
        if any(tag in low for tag in ("emb", "canon", "sink", "ssmax", "char_")):
            return False
        return True
    return _is_2d_hidden


class ResumableTokenLoader:
    """Deterministic NumPy PCG64 token batch loader with exact JSON-serializable state."""

    def __init__(self, tokens: np.ndarray, lens_np: np.ndarray, seq_len: int, seed: int = 42):
        self.tokens = tokens
        self.lens_np = lens_np
        self.seq_len = int(seq_len)
        self.max_start = len(tokens) - self.seq_len - 1
        assert self.max_start > 0, f"Shard too short ({len(tokens)}) for seq_len={self.seq_len}"
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> Tuple[mx.array, int]:
        starts = self.rng.integers(0, self.max_start, size=batch_size)
        idx = starts[:, None] + np.arange(self.seq_len, dtype=np.int64)[None, :]
        batch = self.tokens[idx].astype(np.int32)
        n_bytes = int(self.lens_np[batch[:, 1:]].sum())
        return mx.array(batch, dtype=mx.int32), n_bytes

    def state_dict(self) -> Dict[str, Any]:
        return self.rng.bit_generator.state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.rng.bit_generator.state = state


def _flatten_arrays(tree, prefix: str = "") -> Dict[str, mx.array]:
    out: Dict[str, mx.array] = {}
    if isinstance(tree, mx.array):
        out[prefix] = tree
    elif isinstance(tree, dict):
        for k, v in tree.items():
            nk = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_arrays(v, nk))
    elif isinstance(tree, list):
        for i, v in enumerate(tree):
            nk = f"{prefix}.{i}" if prefix else str(i)
            out.update(_flatten_arrays(v, nk))
    return out


def _restore_arrays(template, flat: Dict[str, mx.array], prefix: str = ""):
    if isinstance(template, mx.array):
        if prefix not in flat:
            raise KeyError(f"Missing checkpoint array key: {prefix}")
        return flat[prefix]
    if isinstance(template, dict):
        return {k: _restore_arrays(v, flat, f"{prefix}.{k}" if prefix else str(k)) for k, v in template.items()}
    if isinstance(template, list):
        return [_restore_arrays(v, flat, f"{prefix}.{i}" if prefix else str(i)) for i, v in enumerate(template)]
    return template


def save_resumable_checkpoint(
    ckpt_dir: Path,
    step: int,
    bytes_seen: int,
    master_params: Dict[str, Any],
    opt: optim.Optimizer,
    loader: ResumableTokenLoader,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mx.eval(master_params, opt.state)
    mx.save_safetensors(str(ckpt_dir / "master_weights.safetensors"), _flatten_arrays(master_params))
    mx.save_safetensors(str(ckpt_dir / "opt_state.safetensors"), _flatten_arrays(opt.state))
    meta = {
        "next_step": int(step + 1),
        "bytes_seen": int(bytes_seen),
        "loader_state": loader.state_dict(),
        "extra": extra_meta or {},
    }
    (ckpt_dir / "trainer_meta.json").write_text(json.dumps(meta, indent=2))


def load_resumable_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    master_params: Dict[str, Any],
    opt: optim.Optimizer,
    loader: ResumableTokenLoader,
) -> Tuple[int, int, Dict[str, Any], Dict[str, Any]]:
    meta = json.loads((ckpt_dir / "trainer_meta.json").read_text())
    flat_w = mx.load(str(ckpt_dir / "master_weights.safetensors"))
    flat_o = mx.load(str(ckpt_dir / "opt_state.safetensors"))

    restored_master = _restore_arrays(master_params, flat_w)
    opt.state = _restore_arrays(opt.state, flat_o)
    model.update(to_bf16(restored_master))
    mx.eval(restored_master, model.state, opt.state)

    loader.load_state_dict(meta["loader_state"])
    return int(meta["next_step"]), int(meta["bytes_seen"]), restored_master, meta.get("extra", {})


def build_resumable_amp_trainer(
    model: nn.Module,
    lens_mx: mx.array,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
    grad_accum: int = 2,
    min_ratio: float = 0.05,
    weight_decay: float = 0.08,
    anytime_w1: float = 0.04,
    anytime_w2: float = 0.08,
    use_checkpoint: bool = True,
):
    assert_no_zero_dim_params(model)
    master_params = to_fp32(model.trainable_parameters())
    mx.eval(master_params)

    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master_params))
    mx.eval(model.parameters())

    muon_s, adam_s = make_cosine_schedules(peak_lr, adam_lr, total_steps, warmup_steps, min_ratio)
    flt = make_v13_normuon_filter(model.cfg.vocab_size)
    opt_nm = NorMuon(learning_rate=muon_s, momentum=0.95, beta2=0.95, weight_decay=weight_decay, nesterov=True, ns_steps=5)
    opt_ad = optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)
    opt = optim.MultiOptimizer([opt_nm, opt_ad], [flt])
    opt.init(master_params)
    mx.eval(opt.state)

    inv_accum = 1.0 / float(grad_accum)

    def compile_grad_for_r(n_loops: int):
        vg = nn.value_and_grad(
            model,
            lambda m, x: m.compute_loss_with_anytime(
                x, lens_mx, include_mtp=True, n_loops_override=n_loops,
                use_checkpoint=use_checkpoint, anytime_w1=anytime_w1, anytime_w2=anytime_w2,
            )[:2],
        )

        def micro_fn(x):
            (loss, bpb), grads = vg(model, x)
            return loss, bpb, grads

        return mx.compile(micro_fn, inputs=[model.state], outputs=[model.state])

    def apply_fp32_master(master_p, raw_grads_fp32):
        grads = tree_map(lambda g: g * inv_accum, raw_grads_fp32)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        new_master = opt.apply_gradients(grads, master_p)
        model.update(to_bf16(new_master))
        return new_master, gnorm, opt_nm.learning_rate

    _compiled_apply = None
    _cached_state_id = None

    def c_apply(master_p, raw_grads_fp32):
        nonlocal _compiled_apply, _cached_state_id
        current_state_id = id(opt.state)
        if _compiled_apply is None or _cached_state_id != current_state_id:
            _compiled_apply = mx.compile(apply_fp32_master, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
            _cached_state_id = current_state_id
        return _compiled_apply(master_p, raw_grads_fp32)

    return master_params, opt, compile_grad_for_r, c_apply, flt
