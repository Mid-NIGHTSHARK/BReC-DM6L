from typing import Any, Dict, List, Optional, Tuple
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import checkpoint

from .config import BReCConfig
from .modules import CoreTransformerBlock, SwiGLU, _neg_inf


class CoreLinearAdapter(nn.Module):
    """Strictly linear, attention-free & MLP-free RMSNorm residual projection for Prelude/Coda."""

    def __init__(self, dims: int):
        super().__init__()
        self.norm = nn.RMSNorm(dims)
        self.proj = nn.Linear(dims, dims, bias=False)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> Tuple[mx.array, None]:
        return x + self.proj(self.norm(x)), None


class CoreAdapterBlock(nn.Module):
    """Attention-free tokenwise SwiGLU adapter (used by legacy v3/tiny presets)."""

    def __init__(self, dims: int, ffn_dims: int):
        super().__init__()
        self.norm = nn.RMSNorm(dims)
        self.ffn = SwiGLU(dims, ffn_dims)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> Tuple[mx.array, None]:
        return x + self.ffn(self.norm(x)), None


class ARLOOPDepthAttention(nn.Module):
    """Sliding-window Attention Residuals across recurrence depth (ARLOOP, Nov 2026)."""

    def __init__(self, d_core: int, max_steps: int, window_size: int = 3):
        super().__init__()
        self.max_steps = max_steps
        self.window_size = window_size
        self.scale = d_core ** -0.5
        self.k_norm = nn.RMSNorm(d_core)
        self.queries = mx.zeros((max_steps, d_core))

    def __call__(self, history: List[mx.array], step_idx: int) -> mx.array:
        if len(history) == 1:
            return history[0]
        recent = history[1:][-self.window_size :]
        window_states = [history[0]] + recent
        S = mx.stack(window_states, axis=2)

        idx = min(step_idx, self.max_steps - 1)
        q = self.queries[idx][None, None, None, :]
        scores = mx.sum(self.k_norm(S) * q, axis=-1) * self.scale
        weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(S.dtype)
        return mx.sum(weights[:, :, :, None] * S, axis=2)


class ParcaeRecurrentCore(nn.Module):
    """Chunk-Level Transformer Core supporting both clean Single-Pass (R=1) and Parcae+ARLOOP Recurrence."""

    def __init__(self, cfg: BReCConfig):
        super().__init__()
        self.cfg = cfg
        self.use_parcae_arloop = cfg.use_parcae_arloop

        if cfg.linear_adapters:
            self.prelude = [CoreLinearAdapter(cfg.d_core) for _ in range(cfg.n_prelude)]
            self.coda = [CoreLinearAdapter(cfg.d_core) for _ in range(cfg.n_coda)]
        else:
            self.prelude = [CoreAdapterBlock(cfg.d_core, cfg.adapter_ffn) for _ in range(cfg.n_prelude)]
            self.coda = [CoreAdapterBlock(cfg.d_core, cfg.adapter_ffn) for _ in range(cfg.n_coda)]

        self.core_layers = [
            CoreTransformerBlock(
                cfg.d_core,
                cfg.core_heads,
                cfg.core_kv_heads,
                cfg.core_ffn,
                cfg.rope_base,
                lora_rank=cfg.lora_rank if self.use_parcae_arloop else 0,
                max_lora_steps=cfg.max_lora_steps if self.use_parcae_arloop else 0,
            )
            for _ in range(cfg.n_core_layers)
        ]

        if self.use_parcae_arloop:
            self.depth_attn = ARLOOPDepthAttention(cfg.d_core, cfg.max_lora_steps, cfg.arloop_window)
            self.log_alpha = mx.zeros((cfg.d_core,))
            self.dt_logit = mx.full((cfg.d_core,), float(cfg.parcae_dt_logit))
            self.inj_norm = nn.RMSNorm(cfg.d_core)
            self.inj_proj = nn.Linear(cfg.d_core, cfg.d_core, bias=False)

        # Single-pass cores use clean 1.0x residual scale; looped cores use 0.5x per-step refinement scale
        init_scale = 1.0 if ((not self.use_parcae_arloop) and cfg.default_eval_depth == 1) else 0.5
        self.core_out_scale = mx.array(init_scale)
        self.final_norm = nn.RMSNorm(cfg.d_core)

    def _build_chunk_mask(self, chunk_mask: mx.array, dtype: mx.Dtype) -> mx.array:
        B, M = chunk_mask.shape
        causal = mx.arange(M)[:, None] >= mx.arange(M)[None, :]
        self_eye = mx.eye(M, dtype=mx.bool_)
        key_valid = chunk_mask[:, None, None, :]
        allowed = causal[None, None, :, :] & (key_valid | self_eye[None, None, :, :])
        return mx.where(allowed, mx.array(0.0, dtype=dtype), _neg_inf(dtype))

    def contractive_params(self) -> Tuple[mx.array, mx.array]:
        if not self.use_parcae_arloop:
            ones = mx.ones((self.cfg.d_core,), dtype=mx.float32)
            zeros = mx.zeros((self.cfg.d_core,), dtype=mx.float32)
            return ones, zeros
        alpha = nn.softplus(self.log_alpha.astype(mx.float32)) + 1e-4
        dt = mx.sigmoid(self.dt_logit.astype(mx.float32))
        decay = mx.exp(-dt * alpha)
        return decay, dt

    def spectral_radius(self) -> mx.array:
        decay, _ = self.contractive_params()
        return mx.max(decay)

    def __call__(
        self,
        x: mx.array,
        chunk_mask: mx.array,
        num_loops: int = 4,
        training: bool = True,
        kv_override: Optional[List[Tuple[mx.array, mx.array]]] = None,
        return_final_kv: bool = False,
        halt_tol: Optional[float] = None,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        attn_mask = self._build_chunk_mask(chunk_mask, x.dtype)
        mask_f = chunk_mask[:, :, None]

        # 1. Optional Prelude Adapter -> anchor embedding e
        e = x
        for layer in self.prelude:
            e, _ = layer(e, mask=attn_mask)
            e = mx.where(mask_f, e, mx.array(0.0, dtype=e.dtype))

        if self.use_parcae_arloop:
            decay, dt = self.contractive_params()
            decay = decay.astype(e.dtype)[None, None, :]
            dt = dt.astype(e.dtype)[None, None, :]
            inj = dt * self.inj_proj(self.inj_norm(e))
        else:
            decay = None
            inj = None

        # 2. Chunk Core Stack (single-pass R=1 or looped R>1)
        h = e
        history: List[mx.array] = [e]
        final_kv: Optional[List[Tuple[mx.array, mx.array]]] = None
        final_drift = mx.array(0.0, dtype=mx.float32)
        loops_executed = 0

        detach_until = max(0, num_loops - self.cfg.k_backprop) if training else 0

        for r in range(num_loops):
            is_last = r == (num_loops - 1)
            need_kv = return_final_kv and is_last
            h_in = self.depth_attn(history, step_idx=r) if self.use_parcae_arloop else h

            cur = h_in
            step_kvs: List[Tuple[mx.array, mx.array]] = []
            for l_idx, layer in enumerate(self.core_layers):
                layer_kv = kv_override[l_idx] if kv_override is not None else None
                if training and self.cfg.use_checkpoint and (r >= detach_until) and (layer_kv is None) and (not need_kv):
                    def _run_block(inp, msk, _layer=layer, _r=r):
                        out_b, _ = _layer(inp, mask=msk, step_idx=_r)
                        return out_b
                    cur = checkpoint(layer, _run_block)(cur, attn_mask)
                else:
                    cur, kv_out = layer(cur, mask=attn_mask, step_idx=r, kv_override=layer_kv, return_kv=need_kv)
                    if need_kv and kv_out is not None:
                        step_kvs.append(kv_out)

            delta = (cur - h_in) * self.core_out_scale.astype(e.dtype)
            if self.use_parcae_arloop:
                h_next = decay * h + inj + delta
            else:
                h_next = h + delta
            h_next = mx.where(mask_f, h_next, mx.array(0.0, dtype=h_next.dtype))

            diff_norm = mx.sqrt(mx.sum((h_next.astype(mx.float32) - h.astype(mx.float32)) ** 2) + 1e-8)
            h_norm = mx.sqrt(mx.sum(h_next.astype(mx.float32) ** 2) + 1e-8)
            final_drift = diff_norm / h_norm

            if training and r < detach_until:
                h_next = mx.stop_gradient(h_next)

            h = h_next
            history.append(h)
            loops_executed = r + 1
            if need_kv:
                final_kv = step_kvs

            if (not training) and (halt_tol is not None) and (r >= 1):
                if float(final_drift.item()) < halt_tol:
                    break

        # 3. Optional Coda Adapter
        out = h
        for layer in self.coda:
            out, _ = layer(out, mask=attn_mask)
            out = mx.where(mask_f, out, mx.array(0.0, dtype=out.dtype))

        out = self.final_norm(out)
        stats: Dict[str, Any] = {
            "loops_executed": loops_executed,
            "final_drift": final_drift,
            "spectral_radius": self.spectral_radius(),
            "state_norm": mx.sqrt(mx.mean(out.astype(mx.float32) ** 2) + 1e-8),
            "final_kv": final_kv,
        }
        return out, stats
