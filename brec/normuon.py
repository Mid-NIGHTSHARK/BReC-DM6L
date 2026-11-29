"""
NorMuon Optimizer (Neuron-Normalized Muon, Li et al. 2025/2026) for Apple MLX:
  - Combines Muon's 5-step quintic Newton-Schulz orthogonalization with per-neuron
    (row-wise) second-moment EMA normalization after orthogonalization.
  - Preserves exact global Frobenius norm of the orthogonalized update before applying
    Moonlight RMS scaling (0.2 * sqrt(max(m, n))) so peak LRs match standard Muon 1:1.
  - Adds ONLY 1 tiny vector of size (m, 1) per 2D matrix (<0.3% extra optimizer RAM).
"""
import math
from typing import Callable, Union

import mlx.core as mx
import mlx.optimizers as optim

from brec.muon import zeropower_via_newtonschulz5


class NorMuon(optim.Optimizer):
    """Neuron-Normalized Muon for 2D hidden weight matrices (drop-in replacement for Muon)."""

    def __init__(
        self,
        learning_rate: Union[float, Callable[[mx.array], mx.array]],
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.05,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
    ):
        super().__init__()
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum = float(momentum)
        self.beta2 = float(beta2)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.eps = float(eps)

    def init_single(self, parameter: mx.array, state: dict):
        state["v"] = mx.zeros_like(parameter)
        if parameter.ndim == 2:
            state["row_v"] = mx.zeros((parameter.shape[0], 1), dtype=mx.float32)
            state["step"] = mx.array(0.0, dtype=mx.float32)

    def apply_single(self, gradient: mx.array, parameter: mx.array, state: dict) -> mx.array:
        lr = self.learning_rate.astype(gradient.dtype)
        v = self.momentum * state["v"] + gradient
        state["v"] = v

        u = (gradient + self.momentum * v) if self.nesterov else v
        if parameter.ndim == 2:
            ortho = zeropower_via_newtonschulz5(u, steps=self.ns_steps).astype(mx.float32)
            step = state["step"] + 1.0
            state["step"] = step

            row_sq = mx.mean(ortho * ortho, axis=1, keepdims=True)
            row_v = self.beta2 * state["row_v"] + (1.0 - self.beta2) * row_sq
            state["row_v"] = row_v
            row_v_hat = row_v / mx.maximum(1.0 - (self.beta2 ** step), 1e-6)

            o_norm = ortho / (mx.sqrt(row_v_hat) + self.eps)
            orig_f = mx.sqrt(mx.sum(ortho * ortho) + 1e-12)
            new_f = mx.sqrt(mx.sum(o_norm * o_norm) + 1e-12)
            o_bal = o_norm * (orig_f / new_f)

            rms_scale = 0.2 * math.sqrt(float(max(parameter.shape[0], parameter.shape[1])))
            update = (o_bal * rms_scale).astype(gradient.dtype)
        else:
            update = u

        if self.weight_decay != 0.0:
            parameter = parameter * (1.0 - lr * self.weight_decay)
        return parameter - lr * update
