"""
Moonlight-Scaled Muon Optimizer (MomentUm Orthogonalized by Newton-Schulz) for Apple MLX:
  - Uses ONLY 1 momentum buffer (50% less optimizer state RAM than AdamW's 2 buffers).
  - Applies 5-step quintic Newton-Schulz orthogonalization to 2D hidden weight matrices.
  - Uses Kimi/Moonlight RMS-matched scaling: 0.2 * sqrt(max(m, n)) so updates match
    AdamW's natural 0.2 RMS across all rectangular aspect ratios.
  - Fully compatible with mlx.optimizers.MultiOptimizer and mx.compile.
"""
import math
from typing import Callable, Union

import mlx.core as mx
import mlx.optimizers as optim


def zeropower_via_newtonschulz5(g: mx.array, steps: int = 5) -> mx.array:
    """5-step quintic Newton-Schulz orthogonalization for 2D matrices (strictly static shapes)."""
    assert g.ndim == 2
    orig_dtype = g.dtype
    x = g.astype(mx.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    norm = mx.sqrt(mx.sum(x * x)) + 1e-7
    x = x / norm

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x

    if transposed:
        x = x.T
    return x.astype(orig_dtype)


class Muon(optim.Optimizer):
    """Muon optimizer for 2D hidden matrices (use inside MultiOptimizer paired with AdamW)."""

    def __init__(
        self,
        learning_rate: Union[float, Callable[[mx.array], mx.array]],
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        super().__init__(schedulers={"learning_rate": learning_rate})
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)

    def init_single(self, parameter: mx.array, state: dict):
        state["v"] = mx.zeros_like(parameter)

    def apply_single(self, gradient: mx.array, parameter: mx.array, state: dict) -> mx.array:
        lr = self.learning_rate.astype(gradient.dtype)
        v = state["v"]
        v = self.momentum * v + gradient
        state["v"] = v

        u = (gradient + self.momentum * v) if self.nesterov else v
        if parameter.ndim == 2:
            ortho = zeropower_via_newtonschulz5(u, steps=self.ns_steps)
            rms_scale = 0.2 * math.sqrt(float(max(parameter.shape[0], parameter.shape[1])))
            update = ortho * rms_scale
        else:
            update = u

        if self.weight_decay != 0.0:
            parameter = parameter * (1.0 - lr * self.weight_decay)
        return parameter - lr * update
