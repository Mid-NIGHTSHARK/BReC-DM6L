"""
Milestone 34 (Track A — BReC-v15 Round 2 Targeted Fix & Frontier Lab):
Directly fixes Lab 33-A's two bottlenecks (6-D activation bloat & uniform-fast Passkey decay)
and tests exact Nov-2026 Stable GDN-2 (arXiv:2611.34051) + Native-R=2 Compute Frontier:
  - Lab 34-A (BReCV15AFastKDAMTModel):
      Zero-6D Midpoint-Shifted 4-D Factored Matmul KDA-FG2 (eliminates ~300 MB of 6-D tensors)
      + Geometric Multi-Timescale Head Init (half-life 2 -> 7 -> 35 -> 200 tokens for Encode-Address
      retrieval per arXiv:2611.01909).
  - Lab 34-B (BReCV15BStableGDN2Model):
      Exact Stable Gated DeltaNet-2 (arXiv:2611.34051, Nov 25 2026):
        u_t = sqrt(b_t) * k_t                         (symmetric channel-wise erase, ||I - u u^T||_2 <= 1)
        r_t = sqrt(1 - d_t^2) * (k_t - u_t)           (decay-regulated residual write)
        S_t = S_{t-1} D_t (I - u_t u_t^T) + (w_t * v_t)(u_t + r_t)^T
      Computed via exact 4-D Factored Midpoint-Shifted Chunkwise-WY (C=16, ZERO 6-D tensors!) + Multi-Timescale Init.
  - Lab 34-C: Exact Lab 34-A configured natively at R=2 (15% R=1 -> 85% R=2, 1/R=0.5).
"""
import math
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v14 import MorphLoopV14Config


def _geom_alpha_scale_init(n_heads: int, d_head: int, fast_rate: float = 0.35, slow_rate: float = 0.0035) -> mx.array:
    """
    Geometric multi-timescale head init (assuming softplus(bias=-2.0) ~= 0.126928):
      Head 0 -> fast syntax (half-life ~2 tok, alpha ~= 0.70)
      ...
      Head H-1 -> persistent needle/passkey (half-life ~200 tok, alpha ~= 0.9965)
    """
    base_sp = math.log1p(math.exp(-2.0))
    rates = np.geomspace(fast_rate, slow_rate, num=max(1, n_heads)).astype(np.float32)
    scales = np.log(rates / base_sp)[:, None]
    scales = np.broadcast_to(scales, (n_heads, d_head)).copy()
    return mx.array(scales, dtype=mx.float32)


def _neumann_inv_c16(A: mx.array, eye: mx.array) -> mx.array:
    """Exact 4-step Neumann doubling (I + A)^(-1) for strictly lower-triangular C=16 A (A^16 == 0)."""
    T = eye - A
    P = mx.matmul(A, A)
    T = mx.matmul(T, eye + P)
    P = mx.matmul(P, P)
    T = mx.matmul(T, eye + P)
    P = mx.matmul(P, P)
    T = mx.matmul(T, eye + P)
    return T


# ======================================================================================
# LAB 34-A: Fast Zero-6D Multi-Timescale KDA-FG2 (Exact 4-D Factored Midpoint Matmul)
# ======================================================================================

class FastMultiTimescaleKDAFG2Branch(nn.Module):
    """
    Mathematically exact C=16 KDA-FG2 using midpoint-shifted 4-D factored matmuls (ZERO 6-D tensors):
      For log_a in [-1.5, -1e-5] and C=16, g in [-24, 0] and |g - g_mid| <= 12 -> exp(+-12) <= 1.63e5.
      (k_i * exp(g_i - g_mid)) @ (k_j * exp(g_mid - g_j))^T == sum_d k_{i,d} k_{j,d} exp(g_{i,d} - g_{j,d})!
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__()
        assert chunk_size == 16
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        self.fg2_gate_alpha = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_alpha.bias = mx.full((inner,), -2.0)
        self.fg2_alpha_scale = _geom_alpha_scale_init(n_heads, d_head)

        self.fg2_gate_bk = nn.Linear(d_model, n_heads, bias=True)
        self.fg2_gate_bk.bias = mx.full((n_heads,), -1.0)

        self.fg2_gate_bv = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_bv.bias = mx.full((inner,), -1.0)

        self.out_norm = nn.RMSNorm(inner)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, inner), dtype=mx.float32)

        idx = mx.arange(chunk_size, dtype=mx.int32)
        self._eye = mx.eye(chunk_size, dtype=mx.float32)
        self._strict_lower = idx[:, None] > idx[None, :]
        self._causal_lower = idx[:, None] >= idx[None, :]

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -5.0, 2.0))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -1.5, -1e-5)

        beta_k = mx.sigmoid(self.fg2_gate_bk(h).transpose(0, 2, 1).astype(mx.float32))
        w_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, log_a, beta_k, w_v

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        q, k, v, log_a, beta_k, w_v = self._project_inputs(x)
        alpha = mx.exp(log_a)
        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        outs = []
        for t in range(L):
            a_t = alpha[:, :, t, :]
            bk_t = beta_k[:, :, t, None]
            wv_t = w_v[:, :, t, :]
            k_t, v_t, q_t = k[:, :, t, :], v[:, :, t, :], q[:, :, t, :]
            S_bar = S * a_t[:, :, None, :]
            r_t = mx.sum(S_bar * k_t[:, :, None, :], axis=-1)
            u_t = (wv_t * v_t) - bk_t * r_t
            S = S_bar + u_t[:, :, :, None] * k_t[:, :, None, :]
            outs.append(mx.sum(S * q_t[:, :, None, :], axis=-1))
        o_all = mx.stack(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)))

    def forward_with_state(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        C, H, D = self.chunk_size, self.n_heads, self.d_head
        pad = (C - (L % C)) % C
        q, k, v, log_a, beta_k, w_v = self._project_inputs(x)
        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
            v = mx.pad(v, [(0, 0), (0, 0), (0, pad), (0, 0)])
            log_a = mx.pad(log_a, [(0, 0), (0, 0), (0, pad), (0, 0)], constant_values=0.0)
            beta_k = mx.pad(beta_k, [(0, 0), (0, 0), (0, pad)], constant_values=0.0)
            w_v = mx.pad(w_v, [(0, 0), (0, 0), (0, pad), (0, 0)], constant_values=0.0)

        L_pad = L + pad
        N = L_pad // C
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        v = v.reshape(B, H, N, C, D)
        log_a = log_a.reshape(B, H, N, C, D)
        beta_k = beta_k.reshape(B, H, N, C)
        w_v = w_v.reshape(B, H, N, C, D)

        g = mx.cumsum(log_a, axis=-2)                       # (B, H, N, C, D) in [-24, 0]
        g_mid = 0.5 * g[:, :, :, -1:, :]
        e_pos = mx.exp(g - g_mid)                           # strictly in [6e-6, 1.63e5]
        e_neg = mx.exp(g_mid - g)

        k_pos = k * e_pos
        k_neg = k * e_neg
        q_pos = q * e_pos

        # Pure 4-D Metal matmuls (ZERO 6-D tensors!)
        kk = mx.matmul(k_pos, k_neg.swapaxes(-1, -2))
        A = mx.where(self._strict_lower, beta_k[..., :, None] * kk, 0.0)
        qk_causal = mx.where(self._causal_lower, mx.matmul(q_pos, k_neg.swapaxes(-1, -2)), 0.0)

        T = _neumann_inv_c16(A, self._eye)
        gamma = mx.exp(g)
        W = mx.matmul(T, (beta_k[..., None] * gamma) * k)
        U = mx.matmul(T, w_v * v)
        q_gamma = q * gamma

        g_end = g[:, :, :, -1:, :]
        gamma_end = mx.exp(g_end)
        k_decay = k * mx.exp(mx.minimum(g_end - g, 0.0))

        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - mx.matmul(W[:, :, c], S.swapaxes(-1, -2))
            o_c = mx.matmul(q_gamma[:, :, c], S.swapaxes(-1, -2)) + mx.matmul(qk_causal[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = S * gamma_end[:, :, c] + mx.matmul(u_tilde.swapaxes(-1, -2), k_decay[:, :, c])

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype))), S

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_state(x)[0]


class BReCV15AFastKDAMTModel(BReCV14Model):
    """Lab 34-A: BReC-v14 with Zero-6D Factored Multi-Timescale KDA-FG2."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = FastMultiTimescaleKDAFG2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


# ======================================================================================
# LAB 34-B: Exact Stable Gated DeltaNet-2 (arXiv:2611.34051, Nov 25 2026) — Zero-6D WY
# ======================================================================================

class StableGDN2Branch(nn.Module):
    """
    Exact Stable Gated DeltaNet-2 (arXiv:2611.34051, Eqs. 11-14):
      d_t       = exp(log_a_t) in (0,1)^D                       (multi-timescale channel decay)
      u_t       = sqrt(b_t) * k_t,  b_t in (0,1)^D              (symmetric channel-wise erase, ||I - u u^T||_2 <= 1)
      r_t       = sqrt(1 - d_t^2) * (k_t - u_t)                 (decay-regulated residual write)
      k_tilde_t = u_t + r_t                                     (total write key)
      z_t       = w_t * v_t,        w_t in (0,1)^D              (channel-wise value write)
      S_t       = S_{t-1} Diag(d_t) (I - u_t u_t^T) + z_t k_tilde_t^T
    Exact 4-D Factored Midpoint-Shifted Chunkwise-WY (C=16, ZERO 6-D tensors!).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__()
        assert chunk_size == 16
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        self.fg2_gate_alpha = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_alpha.bias = mx.full((inner,), -2.0)
        self.fg2_alpha_scale = _geom_alpha_scale_init(n_heads, d_head)

        # Full channel-wise symmetric erase gate b_t in (0,1)^D (128 independent erase gates at 7M)
        self.fg2_gate_bk = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_bk.bias = mx.full((inner,), -1.0)

        # Full channel-wise value write gate w_t in (0,1)^D
        self.fg2_gate_bv = nn.Linear(d_model, inner, bias=True)
        self.fg2_gate_bv.bias = mx.full((inner,), -1.0)

        self.out_norm = nn.RMSNorm(inner)
        self.o_proj = nn.Linear(inner, d_model, bias=False)
        self.o_proj.weight = mx.zeros((d_model, inner), dtype=mx.float32)

        idx = mx.arange(chunk_size, dtype=mx.int32)
        self._eye = mx.eye(chunk_size, dtype=mx.float32)
        self._strict_lower = idx[:, None] > idx[None, :]
        self._causal_lower = idx[:, None] >= idx[None, :]

    def _project_inputs(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        q = self.q_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = self.k_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = self.v_proj(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        a_raw = self.fg2_gate_alpha(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_scale = mx.exp(mx.clip(self.fg2_alpha_scale.astype(mx.float32), -5.0, 2.0))[None, :, None, :]
        log_a = mx.clip(-a_scale * nn.softplus(a_raw), -1.5, -1e-5)
        d_t = mx.exp(log_a)

        b_t = mx.sigmoid(self.fg2_gate_bk(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        w_t = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))

        u = mx.sqrt(mx.maximum(b_t, 1e-6)) * k
        r = mx.sqrt(mx.maximum(1.0 - d_t * d_t, 1e-6)) * (k - u)
        k_tilde = u + r
        z = w_t * v
        return q, u, k_tilde, z, log_a

    def forward_recurrent_ref(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        q, u, k_tilde, z, log_a = self._project_inputs(x)
        d_all = mx.exp(log_a)
        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        outs = []
        for t in range(L):
            S_bar = S * d_all[:, :, t, None, :]
            u_t, kt_t, z_t, q_t = u[:, :, t, :], k_tilde[:, :, t, :], z[:, :, t, :], q[:, :, t, :]
            p_t = mx.sum(S_bar * u_t[:, :, None, :], axis=-1)
            S = S_bar - p_t[:, :, :, None] * u_t[:, :, None, :] + z_t[:, :, :, None] * kt_t[:, :, None, :]
            outs.append(mx.sum(S * q_t[:, :, None, :], axis=-1))
        o_all = mx.stack(outs, axis=2).transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype)))

    def forward_with_state(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = x.shape
        C, H, D = self.chunk_size, self.n_heads, self.d_head
        pad = (C - (L % C)) % C
        q, u, k_tilde, z, log_a = self._project_inputs(x)
        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            u = mx.pad(u, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k_tilde = mx.pad(k_tilde, [(0, 0), (0, 0), (0, pad), (0, 0)])
            z = mx.pad(z, [(0, 0), (0, 0), (0, pad), (0, 0)])
            log_a = mx.pad(log_a, [(0, 0), (0, 0), (0, pad), (0, 0)], constant_values=0.0)

        L_pad = L + pad
        N = L_pad // C
        q = q.reshape(B, H, N, C, D)
        u = u.reshape(B, H, N, C, D)
        k_tilde = k_tilde.reshape(B, H, N, C, D)
        z = z.reshape(B, H, N, C, D)
        log_a = log_a.reshape(B, H, N, C, D)

        g = mx.cumsum(log_a, axis=-2)
        g_mid = 0.5 * g[:, :, :, -1:, :]
        e_pos = mx.exp(g - g_mid)
        e_neg = mx.exp(g_mid - g)

        u_pos = u * e_pos
        u_neg = u * e_neg
        kt_neg = k_tilde * e_neg
        q_pos = q * e_pos

        # Pure 4-D factored WY matrices (ZERO 6-D tensors!)
        A_uu = mx.where(self._strict_lower, mx.matmul(u_pos, u_neg.swapaxes(-1, -2)), 0.0)
        B_ku = mx.where(self._strict_lower, mx.matmul(u_pos, kt_neg.swapaxes(-1, -2)), 0.0)
        M_qk = mx.where(self._causal_lower, mx.matmul(q_pos, kt_neg.swapaxes(-1, -2)), 0.0)
        M_qu = mx.where(self._causal_lower, mx.matmul(q_pos, u_neg.swapaxes(-1, -2)), 0.0)

        T = _neumann_inv_c16(A_uu, self._eye)
        gamma = mx.exp(g)
        W_u = mx.matmul(T, u * gamma)
        P_z = mx.matmul(T, mx.matmul(B_ku, z))
        q_gamma = q * gamma

        g_end = g[:, :, :, -1:, :]
        gamma_end = mx.exp(g_end)
        dec_end = mx.exp(mx.minimum(g_end - g, 0.0))
        kt_dec = k_tilde * dec_end
        u_dec = u * dec_end

        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            P_c = mx.matmul(W_u[:, :, c], S.swapaxes(-1, -2)) + P_z[:, :, c]
            o_c = (
                mx.matmul(q_gamma[:, :, c], S.swapaxes(-1, -2))
                + mx.matmul(M_qk[:, :, c], z[:, :, c])
                - mx.matmul(M_qu[:, :, c], P_c)
            )
            out_chunks.append(o_c)
            S = (
                S * gamma_end[:, :, c]
                + mx.matmul(z[:, :, c].swapaxes(-1, -2), kt_dec[:, :, c])
                - mx.matmul(P_c.swapaxes(-1, -2), u_dec[:, :, c])
            )

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype))), S

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_state(x)[0]


class BReCV15BStableGDN2Model(BReCV14Model):
    """Lab 34-B: BReC-v14 upgraded to Exact Stable GDN-2 (arXiv:2611.34051) + Multi-Timescale Init."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = StableGDN2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)
