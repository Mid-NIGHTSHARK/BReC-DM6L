"""
Milestone 35 (Track A — BReC-v15 Round 3 Surgical Isolation Lab):
Attacks the exact two mechanistic bottlenecks diagnosed in M34 + NeurIPS 2026 'Rotate the Loop':
  - Lab 35-A (BReCV15AHeteroKDAModel):
      Heterogeneous Dual-Mode KDA-FG2 inside Zero-6D 4-D Factored C=16 WY:
        * Heads 0..H_kda-1: Anisotropic channel-wise KDA decay (restored log_a >= -3.5 crisp reset)
          for record Code/Edu compression.
        * Heads H_kda..H-1: Strictly Isotropic scalar-decay FG2 (zero key-direction rotation across
          8,000 tokens!) for razor-sharp Passkey & long-range variable retrieval.
  - Lab 35-B (BReCV15BHeteroStableGDN2Model):
      Heterogeneous Dual-Mode Stable GDN-2 (arXiv:2611.34051) inside Zero-6D 4-D Factored C=16 WY:
        * Heads 0..H_kda-1: Full Stable GDN-2 (channel-wise log_a >= -3.5 + symmetric channel erase
          + decay-regulated residual write).
        * Heads H_kda..H-1: Strictly Isotropic exact FG2-GDN+ subspace (scalar decay, scalar erase,
          k_tilde == k -> zero key rotation!).
  - Lab 35-C (BReCV15CConformalPARCAEModel):
      Blockwise Conformal PARCAE ('Rotate the Loop', arXiv:2610.14030, NeurIPS 2026 Workshop)
      isolated cleanly on exact v0.14.0-baseline (FG2-GDN+):
        * Partitions d_model into G=4 contiguous groups sharing (gamma_g, delta_g) so every group
          preserves intra-group angles (A_g^T A_g = gamma_g^2 I) while rotating each 2D coordinate
          plane by learned angle omega_i per loop step (-572 params, 0 extra KV/RAM/FLOPs).
"""
import math
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from brec.brec_v14 import BReCV14Model
from brec.morphloop_v13_1 import assert_no_zero_dim_params
from brec.morphloop_v13_lab import MorphLoopCanonVResBlock, NoPEGlobalSSMaxSinkCanonBlock
from brec.morphloop_v14 import MorphLoopV14Config
from brec.morphloop_v15_r2_lab import _geom_alpha_scale_init, _neumann_inv_c16


# ======================================================================================
# LAB 35-A: Heterogeneous Dual-Mode Fast KDA-FG2 (2 Anisotropic KDA + 2 Isotropic FG2)
# ======================================================================================

class HeteroFastKDAFG2Branch(nn.Module):
    """
    Zero-6D 4-D Factored C=16 Heterogeneous State Branch:
      - Heads 0..H_kda-1: Channel-wise KDA decay in [-3.5, -1e-5] (crisp syntax resets & multi-scale filters).
      - Heads H_kda..H-1: Strictly Isotropic scalar decay (zero key rotation over 8K+ tokens).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__()
        assert chunk_size == 16 and n_heads >= 2
        self.d_model = d_model
        self.n_heads = n_heads
        self.h_kda = n_heads // 2
        self.h_iso = n_heads - self.h_kda
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        # Anisotropic channel-wise decay for Heads 0..h_kda-1 (fast->medium half-life 2->12 tok)
        self.fg2_gate_alpha_cw = nn.Linear(d_model, self.h_kda * d_head, bias=True)
        self.fg2_gate_alpha_cw.bias = mx.full((self.h_kda * d_head,), -2.0)
        self.fg2_alpha_scale_cw = _geom_alpha_scale_init(self.h_kda, d_head, fast_rate=0.35, slow_rate=0.06)

        # Strictly isotropic scalar decay for Heads h_kda..H-1 (persistent half-life ~10 -> 45 tok)
        self.fg2_gate_alpha_iso = nn.Linear(d_model, self.h_iso, bias=True)
        iso_init = np.linspace(2.2, 3.8, num=self.h_iso, dtype=np.float32)
        self.fg2_gate_alpha_iso.bias = mx.array(iso_init, dtype=mx.float32)

        # Collinear scalar erase per head + channel-wise value write (value write never rotates keys!)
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

        a_cw_raw = self.fg2_gate_alpha_cw(h).reshape(B, L, self.h_kda, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_cw_sc = mx.exp(mx.clip(self.fg2_alpha_scale_cw.astype(mx.float32), -5.0, 2.5))[None, :, None, :]
        log_a_cw = mx.clip(-a_cw_sc * nn.softplus(a_cw_raw), -3.5, -1e-5)

        a_iso = mx.sigmoid(self.fg2_gate_alpha_iso(h).transpose(0, 2, 1).astype(mx.float32))
        log_a_iso = mx.clip(mx.log(mx.maximum(a_iso, 0.03)), -3.5, -1e-5)
        log_a_iso = mx.broadcast_to(log_a_iso[..., None], (B, self.h_iso, L, D))

        log_a = mx.concatenate([log_a_cw, log_a_iso], axis=1)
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

        g = mx.cumsum(log_a, axis=-2)
        g_mid = 0.5 * g[:, :, :, -1:, :]
        e_pos = mx.exp(g - g_mid)
        e_neg = mx.exp(g_mid - g)

        k_pos, k_neg, q_pos = k * e_pos, k * e_neg, q * e_pos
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


class BReCV15AHeteroKDAModel(BReCV14Model):
    """Lab 35-A: BReC-v14 with Heterogeneous Dual-Mode KDA-FG2 (2 KDA [-3.5] + 2 Isotropic FG2)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = HeteroFastKDAFG2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


# ======================================================================================
# LAB 35-B: Heterogeneous Dual-Mode Stable GDN-2 (2 Stable GDN-2 + 2 Isotropic FG2)
# ======================================================================================

class HeteroStableGDN2Branch(nn.Module):
    """
    Zero-6D 4-D Factored C=16 Heterogeneous Stable GDN-2 Branch:
      - Heads 0..H_kda-1: Exact Stable GDN-2 (arXiv:2611.34051) with log_a in [-3.5, -1e-5],
        channel-wise symmetric erase u = sqrt(b_cw)*k, decay-regulated residual write r.
      - Heads H_kda..H-1: Strictly Isotropic exact FG2-GDN+ subspace (scalar decay alpha_t*I,
        scalar erase b_iso, exact write key k_tilde == k -> zero key-direction rotation!).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 16):
        super().__init__()
        assert chunk_size == 16 and n_heads >= 2
        self.d_model = d_model
        self.n_heads = n_heads
        self.h_kda = n_heads // 2
        self.h_iso = n_heads - self.h_kda
        self.d_head = d_head
        self.chunk_size = chunk_size
        inner = n_heads * d_head

        self.norm = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, inner, bias=False)
        self.k_proj = nn.Linear(d_model, inner, bias=False)
        self.v_proj = nn.Linear(d_model, inner, bias=False)

        self.fg2_gate_alpha_cw = nn.Linear(d_model, self.h_kda * d_head, bias=True)
        self.fg2_gate_alpha_cw.bias = mx.full((self.h_kda * d_head,), -2.0)
        self.fg2_alpha_scale_cw = _geom_alpha_scale_init(self.h_kda, d_head, fast_rate=0.35, slow_rate=0.06)

        self.fg2_gate_alpha_iso = nn.Linear(d_model, self.h_iso, bias=True)
        self.fg2_gate_alpha_iso.bias = mx.array(np.linspace(2.2, 3.8, num=self.h_iso, dtype=np.float32))

        self.fg2_gate_bk_cw = nn.Linear(d_model, self.h_kda * d_head, bias=True)
        self.fg2_gate_bk_cw.bias = mx.full((self.h_kda * d_head,), -1.0)
        self.fg2_gate_bk_iso = nn.Linear(d_model, self.h_iso, bias=True)
        self.fg2_gate_bk_iso.bias = mx.full((self.h_iso,), -1.0)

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

        # Heads 0..h_kda-1: Exact Stable GDN-2
        a_cw_raw = self.fg2_gate_alpha_cw(h).reshape(B, L, self.h_kda, D).transpose(0, 2, 1, 3).astype(mx.float32)
        a_cw_sc = mx.exp(mx.clip(self.fg2_alpha_scale_cw.astype(mx.float32), -5.0, 2.5))[None, :, None, :]
        log_a_cw = mx.clip(-a_cw_sc * nn.softplus(a_cw_raw), -3.5, -1e-5)
        d_cw = mx.exp(log_a_cw)
        b_cw = mx.sigmoid(self.fg2_gate_bk_cw(h).reshape(B, L, self.h_kda, D).transpose(0, 2, 1, 3).astype(mx.float32))
        k_cw = k[:, : self.h_kda]
        u_cw = mx.sqrt(mx.maximum(b_cw, 1e-6)) * k_cw
        r_cw = mx.sqrt(mx.maximum(1.0 - d_cw * d_cw, 1e-6)) * (k_cw - u_cw)
        kt_cw = u_cw + r_cw

        # Heads h_kda..H-1: Strictly Isotropic Exact FG2-GDN+ subspace (k_tilde == k)
        a_iso = mx.sigmoid(self.fg2_gate_alpha_iso(h).transpose(0, 2, 1).astype(mx.float32))
        log_a_iso = mx.broadcast_to(mx.clip(mx.log(mx.maximum(a_iso, 0.03)), -3.5, -1e-5)[..., None], (B, self.h_iso, L, D))
        b_iso = mx.sigmoid(self.fg2_gate_bk_iso(h).transpose(0, 2, 1).astype(mx.float32))[..., None]
        k_iso = k[:, self.h_kda :]
        u_iso = mx.sqrt(mx.maximum(b_iso, 1e-6)) * k_iso
        kt_iso = k_iso

        log_a = mx.concatenate([log_a_cw, log_a_iso], axis=1)
        u = mx.concatenate([u_cw, u_iso], axis=1)
        k_tilde = mx.concatenate([kt_cw, kt_iso], axis=1)
        w_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        z = w_v * v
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

        u_pos, u_neg = u * e_pos, u * e_neg
        kt_neg, q_pos = k_tilde * e_neg, q * e_pos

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
        kt_dec, u_dec = k_tilde * dec_end, u * dec_end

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


class BReCV15BHeteroStableGDN2Model(BReCV14Model):
    """Lab 35-B: BReC-v14 with Heterogeneous Dual-Mode Stable GDN-2 (2 Stable GDN-2 + 2 Isotropic FG2)."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray):
        super().__init__(cfg, vocab_bytes_np)
        self.fg2_branch = HeteroStableGDN2Branch(
            cfg.d_model, n_heads=cfg.fg2_heads, d_head=cfg.fg2_d_head, chunk_size=16
        )
        assert_no_zero_dim_params(self)


# ======================================================================================
# LAB 35-C: Blockwise Conformal PARCAE ('Rotate the Loop', arXiv:2610.14030, NeurIPS 2026)
# ======================================================================================

class RecurrentCoreConformalPARCAE(nn.Module):
    """
    Replaces free-diagonal PARCAE with Blockwise Conformal PARCAE (arXiv:2610.14030):
      - Partitions d_model into G=4 contiguous groups sharing (gamma_g, delta_g), preserving
        all intra-group angles (A_g^T A_g == gamma_g^2 * I).
      - Applies learned 2D planar rotations R(omega_i) across all d_model/2 planes each loop
        ('RoPE along the depth axis'), preventing eigenbasis collapse across recurrent steps.
    """

    def __init__(self, cfg: MorphLoopV14Config, n_groups: int = 4):
        super().__init__()
        assert cfg.d_model % (2 * n_groups) == 0, f"d_model={cfg.d_model} must be divisible by 2*n_groups"
        self.d_model = cfg.d_model
        self.n_groups = n_groups
        self.planes_per_group = (cfg.d_model // 2) // n_groups

        r_scale = 1.0 / float(max(1, cfg.n_loops))
        self.loop_local = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, resid_scale=r_scale, use_v_res=True,
        )
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # Groupwise contraction & injection rates (4 groups: fast -> slow timescales)
        self.conformal_decay_logit = mx.array(np.linspace(0.6, 1.8, num=n_groups, dtype=np.float32))
        self.conformal_dt_logit = mx.array(np.linspace(-0.6, -1.8, num=n_groups, dtype=np.float32))
        # Geometric per-plane depth frequencies (~3 deg to ~23 deg per loop step)
        omega_init = np.geomspace(0.05, 0.40, num=cfg.d_model // 2).astype(np.float32)
        self.conformal_omega = mx.array(omega_init, dtype=mx.float32)
        self.step_scale = mx.ones((1,), dtype=mx.float32)

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        B, L, D = h.shape
        G, Pg = self.n_groups, self.planes_per_group
        hp = h.reshape(B, L, G, Pg, 2)
        w = self.conformal_omega.astype(mx.float32).reshape(1, 1, G, Pg)
        c = mx.cos(w).astype(h.dtype)
        s = mx.sin(w).astype(h.dtype)
        x0, x1 = hp[..., 0], hp[..., 1]
        r0 = c * x0 - s * x1
        r1 = s * x0 + c * x1

        gamma = mx.sigmoid(self.conformal_decay_logit.astype(mx.float32)).reshape(1, 1, G, 1, 1).astype(h.dtype)
        h_rot = (mx.stack([r0, r1], axis=-1) * gamma).reshape(B, L, D)

        inj = self.inj_proj(self.inj_norm(h0)).reshape(B, L, G, 2 * Pg)
        delta = mx.sigmoid(self.conformal_dt_logit.astype(mx.float32)).reshape(1, 1, G, 1).astype(h.dtype)
        return h_rot + (inj * delta).reshape(B, L, D)

    def step_later_hoisted(
        self, h: mx.array, h0: mx.array, v0: mx.array,
        k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array, swa_mask: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class BReCV15CConformalPARCAEModel(BReCV14Model):
    """Lab 35-C: Exact v0.14.0-baseline (FG2-GDN+) upgraded with Blockwise Conformal PARCAE."""

    def __init__(self, cfg: MorphLoopV14Config, vocab_bytes_np: np.ndarray, n_groups: int = 4):
        super().__init__(cfg, vocab_bytes_np)
        self.rec = RecurrentCoreConformalPARCAE(cfg, n_groups=n_groups)
        assert_no_zero_dim_params(self)
