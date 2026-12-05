"""
Milestone 60 — BReC-DM6L-v2.4 Zero-KV Component Polish (brec/brec_dm6l_m60.py):
Two single-variable A/B upgrades on top of locked v0.17.0-dm6l-v2 (M58-A, after_global2 Dense):
  1. M60-A (`dm6l_v24_fg2conv`):
       Adds a fused causal QKV short depthwise conv (CanonK4 + SiLU) inside FG2-GDN2-Neg before
       L2-normalization (matching Qwen3-Next / Gated DeltaNet's Conv1d(k=4) -> SiLU -> L2Norm frontend).
       Cost: +1.5K params (+0.01%), +2.25 KB fixed state (0 per-token KV growth).
  2. M60-B (`dm6l_v24_dualeng`):
       Strict iso-param, iso-FLOP Dual-Depth Split VectorizedEngram: splits d_emb_head=24 at after_global2
       into d_emb_head=12 at after_global2 + d_emb_head=12 at after_global4 (both safely downstream of
       the atomic local_0 -> FG2 -> local_1 -> [GlobalKV] core).
       Cost: exact same 4.71M table params and 147K projection params, +2.26 KB fixed state.
"""
import math
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.brec_dm6l import make_dm6l_9m_config
from brec.brec_dm6l_m54 import FG2GDN2NegBranch, _invert_unit_lower_tri
from brec.brec_dm6l_m56 import VectorizedEngramModule
from brec.eval_v2 import _apply_rope_pos
from brec.fair_hybrid import (
    CanonK4,
    FairGlobalNoPEBlock,
    FairHybridConfig,
    FairLocalSWABlock,
    _scatter_ring,
    _tail_buf3,
)
from brec.morphchar import LightweightMTPHead
from brec.morphloop import make_swa_mask
from brec.morphloop_v13_1 import assert_no_zero_dim_params


class FG2GDN2NegConvBranch(FG2GDN2NegBranch):
    """
    FG2-GDN2-Neg upgraded with a fused causal k=4 depthwise short-conv + SiLU on (Q, K, V)
    prior to L2 normalization. Uses CanonK4 (zero-init residual taps, named "canon" -> AdamWD)
    for zero-perturbation step-0 initialization and exact O(1) step_one parity.
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_head: int = 32, chunk_size: int = 32):
        super().__init__(d_model, n_heads=n_heads, d_head=d_head, chunk_size=chunk_size)
        self.qkv_canon = CanonK4(3 * n_heads * d_head)

    def _project_inputs_with_buf(self, x: mx.array):
        B, L, _ = x.shape
        H, D = self.n_heads, self.d_head
        h = self.norm(x)
        qkv_raw = mx.concatenate([self.q_proj(h), self.k_proj(h), self.v_proj(h)], axis=-1)
        qkv_buf = _tail_buf3(qkv_raw)
        qkv = nn.silu(self.qkv_canon(qkv_raw))
        q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)

        q = q_raw.reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        k = k_raw.reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        v = v_raw.reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).transpose(0, 2, 1).astype(mx.float32))
        beta_k = 2.0 * mx.sigmoid(self.fg2_gate_bk(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(B, L, H, D).transpose(0, 2, 1, 3).astype(mx.float32))
        return q, k, v, alpha, beta_k, beta_v, qkv_buf

    def forward_with_state_and_buf(self, x: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        B, L, _ = x.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        q, k, v, alpha, beta_k, beta_v, qkv_buf = self._project_inputs_with_buf(x)
        e = beta_k * k
        z = beta_v * v

        if pad > 0:
            q = mx.pad(q, [(0, 0), (0, 0), (0, pad), (0, 0)])
            k = mx.pad(k, [(0, 0), (0, 0), (0, pad), (0, 0)])
            e = mx.pad(e, [(0, 0), (0, 0), (0, pad), (0, 0)])
            z = mx.pad(z, [(0, 0), (0, 0), (0, pad), (0, 0)])
            alpha = mx.pad(alpha, [(0, 0), (0, 0), (0, pad)], constant_values=1.0)

        L_pad = L + pad
        N = L_pad // C
        H, D = self.n_heads, self.d_head
        q = q.reshape(B, H, N, C, D)
        k = k.reshape(B, H, N, C, D)
        e = e.reshape(B, H, N, C, D)
        z = z.reshape(B, H, N, C, D)
        alpha = alpha.reshape(B, H, N, C)

        log_a = mx.log(mx.maximum(alpha, 1e-4))
        g = mx.cumsum(log_a, axis=-1)
        gamma = mx.exp(g)
        g_diff = g[..., :, None] - g[..., None, :]
        Gamma_strict = mx.where(self._strict_lower, mx.exp(mx.where(self._strict_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)
        Gamma_causal = mx.where(self._causal_lower, mx.exp(mx.where(self._causal_lower, mx.minimum(g_diff, 0.0), 0.0)), 0.0)

        ek = mx.matmul(e, k.swapaxes(-1, -2))
        A = Gamma_strict * ek
        T = _invert_unit_lower_tri(A)

        W = mx.matmul(T, gamma[..., None] * e)
        U = mx.matmul(T, z)
        qk_g = mx.matmul(q, k.swapaxes(-1, -2)) * Gamma_causal

        g_end = g[..., -1:]
        gamma_end = mx.exp(g_end)[..., None]
        k_decay = k * mx.exp(mx.minimum(g_end - g, 0.0))[..., None]

        S = mx.zeros((B, H, D, D), dtype=mx.float32)
        out_chunks = []
        for c in range(N):
            u_tilde = U[:, :, c] - mx.matmul(W[:, :, c], S.swapaxes(-1, -2))
            o_c = mx.matmul(q[:, :, c] * gamma[:, :, c, :, None], S.swapaxes(-1, -2)) + mx.matmul(qk_g[:, :, c], u_tilde)
            out_chunks.append(o_c)
            S = gamma_end[:, :, c] * S + mx.matmul(u_tilde.swapaxes(-1, -2), k_decay[:, :, c])

        o_all = mx.stack(out_chunks, axis=2).reshape(B, H, L_pad, D)[:, :, :L, :]
        o_all = o_all.transpose(0, 2, 1, 3).reshape(B, L, H * D)
        return x + self.o_proj(self.out_norm(o_all.astype(x.dtype))), S, qkv_buf

    def forward_with_state(self, x: mx.array) -> Tuple[mx.array, mx.array]:
        y, s, _ = self.forward_with_state_and_buf(x)
        return y, s

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward_with_state_and_buf(x)[0]

    def step_one_with_buf(self, x_t: mx.array, S: mx.array, qkv_buf: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        H, D = self.n_heads, self.d_head
        h = self.norm(x_t)
        qkv_raw = mx.concatenate([self.q_proj(h), self.k_proj(h), self.v_proj(h)], axis=-1)
        qkv_c, new_qkv_buf = self.qkv_canon.step_one(qkv_raw, qkv_buf)
        qkv = nn.silu(qkv_c)
        q_raw, k_raw, v_raw = mx.split(qkv, 3, axis=-1)

        q = q_raw.reshape(1, H, D).astype(mx.float32)
        k = k_raw.reshape(1, H, D).astype(mx.float32)
        v = v_raw.reshape(1, H, D).astype(mx.float32)
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        alpha = mx.sigmoid(self.fg2_gate_alpha(h).reshape(1, H, 1, 1).astype(mx.float32))
        beta_k = 2.0 * mx.sigmoid(self.fg2_gate_bk(h).reshape(1, H, D).astype(mx.float32))
        beta_v = mx.sigmoid(self.fg2_gate_bv(h).reshape(1, H, D).astype(mx.float32))

        e = beta_k * k
        z = beta_v * v
        se = mx.sum(S * e[:, :, None, :], axis=-1)
        u_t = z - alpha[..., 0] * se
        S_new = alpha * S + u_t[:, :, :, None] * k[:, :, None, :]
        o_t = mx.sum(S_new * q[:, :, None, :], axis=-1).reshape(1, 1, H * D)
        y_t = x_t + self.o_proj(self.out_norm(o_t.astype(x_t.dtype)))
        return y_t, S_new, new_qkv_buf


class BReCDM6LM60Model(nn.Module):
    """BReC-DM6L-v2.4 with flags for FG2 QKV ShortConv-k4 and Iso-Param Dual-Depth Engram (after_global2 + after_global4)."""

    def __init__(
        self,
        cfg: FairHybridConfig,
        vocab_bytes_np: np.ndarray,
        use_fg2_shortconv: bool = False,
        use_dual_engram: bool = False,
        fg2_heads: int = 4,
        fg2_d_head: int = 32,
        fg2_chunk_size: int = 32,
        engram_d_emb_head: int = 24,
        engram_bigram_sizes=None,
        engram_trigram_sizes=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.use_fg2_shortconv = bool(use_fg2_shortconv)
        self.use_dual_engram = bool(use_dual_engram)
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)
        d_head = cfg.d_model // cfg.n_heads

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.ones((1,), dtype=mx.float32)

        self.local_0 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=False)
        if self.use_fg2_shortconv:
            self.fg2_branch = FG2GDN2NegConvBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)
        else:
            self.fg2_branch = FG2GDN2NegBranch(cfg.d_model, n_heads=fg2_heads, d_head=fg2_d_head, chunk_size=fg2_chunk_size)
        self.local_1 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)
        self.sink_k = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)
        self.sink_v = mx.zeros((1, cfg.n_kv_heads, 1, d_head), dtype=mx.float32)

        self.global_2 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        if self.use_dual_engram:
            assert engram_d_emb_head % 2 == 0
            half_d = engram_d_emb_head // 2
            self.engram_g2 = VectorizedEngramModule(
                cfg.d_model, d_emb_head=half_d, bigram_sizes=engram_bigram_sizes, trigram_sizes=engram_trigram_sizes
            )
            self.engram_g4 = VectorizedEngramModule(
                cfg.d_model, d_emb_head=half_d, bigram_sizes=engram_bigram_sizes, trigram_sizes=engram_trigram_sizes
            )
        else:
            self.engram_g2 = VectorizedEngramModule(
                cfg.d_model, d_emb_head=engram_d_emb_head, bigram_sizes=engram_bigram_sizes, trigram_sizes=engram_trigram_sizes
            )

        self.local_3 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)
        self.global_4 = FairGlobalNoPEBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn)
        self.local_5 = FairLocalSWABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta, use_v_res=True)

        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]
        assert_no_zero_dim_params(self)

    def compute_effective_embeddings(self) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.char_alpha.astype(c.dtype)
        return e_id + e_char

    def _build_global_kv_nope(self, h: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array]:
        B, L, _ = h.shape
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h)
        gk = self.global_k_norm(self.global_k_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3))
        gv = self.global_v_proj(hn).reshape(B, L, n_kv, dh).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(gv.dtype)
        gv = (1.0 - lam) * gv + lam * v0
        return gk, gv

    def _ckpt_fg2(self, h: mx.array) -> mx.array:
        def _inner(p, h_i):
            self.fg2_branch.update(p)
            return self.fg2_branch(h_i)
        return mx.checkpoint(_inner)(self.fg2_branch.trainable_parameters(), h)

    def _ckpt_gl_with_eng(self, g_block, eng_mod, l_block, h, v0, token_ids, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, ep, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            eng_mod.update(ep)
            l_block.update(lp)
            h_g = g_block(h_i, ka, va, gm, lpos)
            h_e = eng_mod(h_g, token_ids)
            return l_block(h_e, swa_mask=sm, v0=v0_i)
        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(),
            eng_mod.trainable_parameters(),
            l_block.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def _ckpt_pair(self, g_block, l_block, h, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(gp, lp, h_i, v0_i, ka, va, gm, lpos, sm):
            g_block.update(gp)
            l_block.update(lp)
            h_g = g_block(h_i, ka, va, gm, lpos)
            return l_block(h_g, swa_mask=sm, v0=v0_i)
        return mx.checkpoint(_inner)(
            g_block.trainable_parameters(),
            l_block.trainable_parameters(),
            h, v0, k_all, v_all, g_mask, log_pos, swa_mask,
        )

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings()
        x = e_eff[token_ids]

        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)

        h, v0 = self.local_0(x, swa_mask=swa_mask, return_v=True)
        h = self._ckpt_fg2(h) if do_ckpt else self.fg2_branch(h)
        h = self.local_1(h, swa_mask=swa_mask, v0=v0)

        gk, gv = self._build_global_kv_nope(h, v0)
        n_kv = self.cfg.n_kv_heads
        dh = self.cfg.d_model // self.cfg.n_heads
        sk = mx.broadcast_to(self.sink_k.astype(gk.dtype), (B, n_kv, 1, dh))
        sv = mx.broadcast_to(self.sink_v.astype(gv.dtype), (B, n_kv, 1, dh))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        if do_ckpt:
            h = self._ckpt_gl_with_eng(self.global_2, self.engram_g2, self.local_3, h, v0, token_ids, k_all, v_all, g_mask, log_pos, swa_mask)
            if self.use_dual_engram:
                h = self._ckpt_gl_with_eng(self.global_4, self.engram_g4, self.local_5, h, v0, token_ids, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self._ckpt_pair(self.global_4, self.local_5, h, v0, k_all, v_all, g_mask, log_pos, swa_mask)
        else:
            h = self.global_2(h, k_all, v_all, g_mask, log_pos)
            h = self.engram_g2(h, token_ids)
            h = self.local_3(h, swa_mask=swa_mask, v0=v0)
            h = self.global_4(h, k_all, v_all, g_mask, log_pos)
            if self.use_dual_engram:
                h = self.engram_g4(h, token_ids)
            h = self.local_5(h, swa_mask=swa_mask, v0=v0)
        return self.core_norm(h), e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: bool = False) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(token_ids, use_checkpoint=use_checkpoint)
        targets = token_ids[:, 1:]
        ntp_logits = h[:, :-1, :] @ e_eff.T
        ce_ntp = nn.losses.cross_entropy(ntp_logits, targets, reduction="none").astype(mx.float32)
        nll_sum = mx.sum(ce_ntp)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    h_k = head(h[:, :-shift, :])
                    ce_k = nn.losses.cross_entropy(h_k @ e_eff.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k
        return total_loss, exact_bpb, n_bytes

    def ssmax_mean(self) -> float:
        vals = [
            mx.mean(nn.softplus(self.global_2.ssmax_s.astype(mx.float32))),
            mx.mean(nn.softplus(self.global_4.ssmax_s.astype(mx.float32))),
        ]
        m = mx.mean(mx.stack(vals))
        mx.eval(m)
        return float(m.item())

    def diagnostic_metrics(self) -> Dict[str, float]:
        bk = mx.mean(2.0 * mx.sigmoid(self.fg2_branch.fg2_gate_bk.bias.astype(mx.float32)))
        bv = mx.mean(mx.sigmoid(self.fg2_branch.fg2_gate_bv.bias.astype(mx.float32)))
        wv2 = mx.sqrt(mx.mean(self.engram_g2.w_v.weight.astype(mx.float32) ** 2))
        mx.eval(bk, bv, wv2)
        out = {
            "gdn2_bk": round(float(bk.item()), 4),
            "gdn2_bv": round(float(bv.item()), 4),
            "eng2_wv_rms": round(float(wv2.item()), 4),
        }
        if self.use_fg2_shortconv:
            cm = mx.max(mx.abs(self.fg2_branch.qkv_canon.w.astype(mx.float32)))
            mx.eval(cm)
            out["fg2_conv_max"] = round(float(cm.item()), 4)
        if self.use_dual_engram:
            wv4 = mx.sqrt(mx.mean(self.engram_g4.w_v.weight.astype(mx.float32) ** 2))
            mx.eval(wv4)
            out["eng4_wv_rms"] = round(float(wv4.item()), 4)
        return out

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        return {"total": total}


class StaticBReCDM6LM60Engine:
    """Compiled sync-free Metal static-KV/ring/Canon/GDN2(+ShortConv)/Engram(1 or 2 depth) decode engine."""

    def __init__(self, model: BReCDM6LM60Model, global_cap: int = 4096):
        self.model = model
        self.cfg = model.cfg
        self.W = int(model.cfg.swa_window)
        self.cap = int(global_cap)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        half = self.d_head // 2
        self._inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / self.d_head)))
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._g_idx = mx.arange(self.cap + 1, dtype=mx.int32)
        self._compile_kernel()

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        w_idx = self._w_idx
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model
        use_sc = m.use_fg2_shortconv
        use_de = m.use_dual_engram

        def _local_step(block: FairLocalSWABlock, x, rk, rv, pos_arr, b_ca, b_cc, v0=None):
            h_n1 = block.norm1(x)
            h, n_ca = block.canon_a.step_one(h_n1, b_ca)
            q = block.q_norm(block.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3))
            k = block.k_norm(block.k_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3))
            v = block.v_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
            q = _apply_rope_pos(q, pos_arr, inv_freq)
            k = _apply_rope_pos(k, pos_arr, inv_freq)
            v_raw = v
            if block.use_v_res and v0 is not None:
                lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
                v = (1.0 - lam) * v + lam * v0

            slot = pos_arr % W
            is_s = (w_idx == slot)[None, None, :, None]
            new_rk = mx.where(is_s, k, rk)
            new_rv = mx.where(is_s, v, rv)
            zero = mx.array(0.0, dtype=x.dtype)
            neg = mx.array(-1e9, dtype=x.dtype)
            valid = (pos_arr >= W) | (w_idx <= pos_arr)
            s_mask = mx.where(valid, zero, neg)[None, None, None, :]
            out = mx.fast.scaled_dot_product_attention(q, new_rk, new_rv, scale=block.scale, mask=s_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            x = x + block.ffn(hc)
            return x, new_rk, new_rv, n_ca, n_cc, v_raw

        def _global_step(block: FairGlobalNoPEBlock, x, glb_k, glb_v, g_mask, pos_arr, b_ca, b_cc):
            h_n1 = block.norm1(x)
            h, n_ca = block.canon_a.step_one(h_n1, b_ca)
            q = block.q_norm(block.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3))
            log_p = mx.log1p(pos_arr.astype(mx.float32) / 128.0)
            q = q * (1.0 + nn.softplus(block.ssmax_s) * log_p).astype(q.dtype)
            out = mx.fast.scaled_dot_product_attention(q, glb_k, glb_v, scale=block.scale, mask=g_mask)
            g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(1, 1, D))
            h_n2 = block.norm2(x)
            hc, n_cc = block.canon_c.step_one(h_n2, b_cc)
            x = x + block.ffn(hc)
            return x, n_ca, n_cc

        def step_fn(tok_id, pos_arr, rk_s, rv_s, glb_k, glb_v, cbuf, fg2_s, fg2_cb, eng_u2, eng_cb2, eng_u4, eng_cb4):
            x = e_eff[tok_id]
            h, rk0, rv0, b0, b1, v0 = _local_step(m.local_0, x, rk_s[0], rv_s[0], pos_arr, cbuf[0], cbuf[1], v0=None)
            if use_sc:
                h, fg2_s, fg2_cb = m.fg2_branch.step_one_with_buf(h, fg2_s, fg2_cb)
            else:
                h, fg2_s = m.fg2_branch.step_one(h, fg2_s)
            h, rk1, rv1, b2, b3, _ = _local_step(m.local_1, h, rk_s[1], rv_s[1], pos_arr, cbuf[2], cbuf[3], v0=v0)

            hn = m.global_kv_norm(h)
            gk = m.global_k_norm(m.global_k_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3))
            gv = m.global_v_proj(hn).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
            lam = mx.sigmoid(m.global_v_res_logit).astype(gv.dtype)
            gv = (1.0 - lam) * gv + lam * v0
            slot_pos = pos_arr + 1
            is_g = (g_idx == slot_pos)[None, None, :, None]
            glb_k = mx.where(is_g, gk, glb_k)
            glb_v = mx.where(is_g, gv, glb_v)
            zero = mx.array(0.0, dtype=x.dtype)
            neg = mx.array(-1e9, dtype=x.dtype)
            g_mask = mx.where(g_idx <= slot_pos, zero, neg)[None, None, None, :]

            h, b4, b5 = _global_step(m.global_2, h, glb_k, glb_v, g_mask, pos_arr, cbuf[4], cbuf[5])
            h, eng_u2, eng_cb2 = m.engram_g2.step_one(h, tok_id, eng_u2, eng_cb2)
            h, rk3, rv3, b6, b7, _ = _local_step(m.local_3, h, rk_s[2], rv_s[2], pos_arr, cbuf[6], cbuf[7], v0=v0)
            h, b8, b9 = _global_step(m.global_4, h, glb_k, glb_v, g_mask, pos_arr, cbuf[8], cbuf[9])
            if use_de:
                h, eng_u4, eng_cb4 = m.engram_g4.step_one(h, tok_id, eng_u4, eng_cb4)
            h, rk5, rv5, b10, b11, _ = _local_step(m.local_5, h, rk_s[3], rv_s[3], pos_arr, cbuf[10], cbuf[11], v0=v0)

            logits = (m.core_norm(h) @ e_eff.T)[0, 0]
            new_rks = mx.stack([rk0, rk1, rk3, rk5], axis=0)
            new_rvs = mx.stack([rv0, rv1, rv3, rv5], axis=0)
            new_cbuf = mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0)
            return logits, new_rks, new_rvs, glb_k, glb_v, new_cbuf, fg2_s, fg2_cb, eng_u2, eng_cb2, eng_u4, eng_cb4

        self.c_step = mx.compile(step_fn)

    def _prefill_local(self, block: FairLocalSWABlock, x: mx.array, swa_mask: mx.array, v0: Optional[mx.array] = None):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, T, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        v_raw = v
        if block.use_v_res and v0 is not None:
            lam = mx.sigmoid(block.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        x = x + block.ffn(block.canon_c(h_n2))
        rk, rv = _scatter_ring(k, v, self.W)
        return x, rk, rv, ca_buf, cc_buf, v_raw

    def _prefill_global(self, block: FairGlobalNoPEBlock, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array):
        B, T, D = x.shape
        h_n1 = block.norm1(x)
        ca_buf = _tail_buf3(h_n1)
        h = block.canon_a(h_n1)
        q = block.q_norm(block.q_proj(h).reshape(B, T, block.n_heads, block.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(block.ssmax_s) * log_pos).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=block.scale, mask=g_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        x = x + block.o_proj((out * g).transpose(0, 2, 1, 3).reshape(B, T, D))
        h_n2 = block.norm2(x)
        cc_buf = _tail_buf3(h_n2)
        return x + block.ffn(block.canon_c(h_n2)), ca_buf, cc_buf

    def prefill(self, token_ids: mx.array, n_loops: int = 1) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)

        h, rk0, rv0, b0, b1, v0 = self._prefill_local(m.local_0, x, swa_mask, v0=None)
        if m.use_fg2_shortconv:
            h, fg2_s, fg2_cb = m.fg2_branch.forward_with_state_and_buf(h)
        else:
            h, fg2_s = m.fg2_branch.forward_with_state(h)
            fg2_cb = mx.zeros((1, 3, 1), dtype=x.dtype)
        h, rk1, rv1, b2, b3, _ = self._prefill_local(m.local_1, h, swa_mask, v0=v0)

        gk_t, gv_t = m._build_global_kv_nope(h, v0)
        glb_k = mx.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gk_t.dtype)
        glb_v = mx.zeros((1, self.n_kv, self.cap + 1, self.d_head), dtype=gv_t.dtype)
        glb_k[:, :, 0:1, :] = m.sink_k.astype(gk_t.dtype)
        glb_v[:, :, 0:1, :] = m.sink_v.astype(gv_t.dtype)
        glb_k[:, :, 1 : T + 1, :] = gk_t
        glb_v[:, :, 1 : T + 1, :] = gv_t

        k_all = glb_k[:, :, : T + 1, :]
        v_all = glb_v[:, :, : T + 1, :]
        row = mx.arange(T, dtype=mx.int32)[:, None]
        col = mx.arange(T + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(T, dtype=mx.float32)[None, None, :, None] / 128.0)

        h, b4, b5 = self._prefill_global(m.global_2, h, k_all, v_all, g_mask, log_pos)
        h, eng_u2, eng_cb2 = m.engram_g2.forward_with_state(h, token_ids)
        h, rk3, rv3, b6, b7, _ = self._prefill_local(m.local_3, h, swa_mask, v0=v0)
        h, b8, b9 = self._prefill_global(m.global_4, h, k_all, v_all, g_mask, log_pos)
        if m.use_dual_engram:
            h, eng_u4, eng_cb4 = m.engram_g4.forward_with_state(h, token_ids)
        else:
            eng_u4 = mx.zeros((1, 2), dtype=mx.uint32)
            eng_cb4 = mx.zeros((1, 3, 1), dtype=x.dtype)
        h, rk5, rv5, b10, b11, _ = self._prefill_local(m.local_5, h, swa_mask, v0=v0)

        logits = m.core_norm(h) @ self.e_eff.T
        return logits, {
            "rk_s": mx.stack([rk0, rk1, rk3, rk5], axis=0),
            "rv_s": mx.stack([rv0, rv1, rv3, rv5], axis=0),
            "glb_k": glb_k,
            "glb_v": glb_v,
            "cbuf": mx.stack([b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11], axis=0),
            "fg2_s": fg2_s,
            "fg2_cb": fg2_cb,
            "eng_u2": eng_u2,
            "eng_cb2": eng_cb2,
            "eng_u4": eng_u4,
            "eng_cb4": eng_cb4,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        (
            logits,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["fg2_cb"],
            state["eng_u2"],
            state["eng_cb2"],
            state["eng_u4"],
            state["eng_cb4"],
        ) = self.c_step(
            tok_arr,
            pos_arr,
            state["rk_s"],
            state["rv_s"],
            state["glb_k"],
            state["glb_v"],
            state["cbuf"],
            state["fg2_s"],
            state["fg2_cb"],
            state["eng_u2"],
            state["eng_cb2"],
            state["eng_u4"],
            state["eng_cb4"],
        )
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        ring_toks = min(active_len, self.W)
        kv_bytes = (4 * ring_toks + (active_len + 1)) * 2 * self.n_kv * self.d_head * 2
        canon_bytes = 12 * 3 * self.cfg.d_model * 2
        fg2_hd = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head
        fg2_bytes = self.model.fg2_branch.n_heads * self.model.fg2_branch.d_head * self.model.fg2_branch.d_head * 4
        if self.model.use_fg2_shortconv:
            fg2_bytes += 3 * (3 * fg2_hd) * 2
        n_eng = 2 if self.model.use_dual_engram else 1
        engram_bytes = n_eng * (3 * self.cfg.d_model * 2 + 8)
        return round((kv_bytes + canon_bytes + fg2_bytes + engram_bytes) / 1024.0, 2)


def build_m60_model(job_key: str, seq_len: int, vocab_bytes_np: np.ndarray) -> Tuple[BReCDM6LM60Model, FairHybridConfig]:
    cfg = make_dm6l_9m_config(seq_len=seq_len)
    cfg.use_checkpoint = False
    if job_key == "dm6l_v24_fg2conv":
        cfg.name = "brec-dm6l-v24-fg2conv-14m"
        return BReCDM6LM60Model(cfg, vocab_bytes_np, use_fg2_shortconv=True, use_dual_engram=False), cfg
    if job_key == "dm6l_v24_dualeng":
        cfg.name = "brec-dm6l-v24-dualeng-14m"
        return BReCDM6LM60Model(cfg, vocab_bytes_np, use_fg2_shortconv=False, use_dual_engram=True), cfg
    raise ValueError(f"Unknown M60 job_key: {job_key}")
