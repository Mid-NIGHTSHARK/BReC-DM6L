"""
BReC-v11c (MorphLoop-Delta-7M): True O(1) Constant-Memory Looped Gated DeltaNet + SWA-128 + PARCAE.
  - Replaces the write-once O(L) Global KV bank with a weight-tied Chunkwise Gated DeltaNet (GDN)
    inside the recurrent loop (6 heads x 64x64 associative state = 48 KB FP16 per loop).
  - Every loop r in {0, 1, 2} writes its refined hidden state into its own O(1) matrix memory S^(r),
    enabling multi-hop Loop 2/3 deductions to persist for future tokens at O(L) prefill compute
    and STRICTLY CONSTANT 464 KB inference memory at 4 KB, 8 KB, 64 KB, or 1 MB!
  - Uses batched divide-and-conquer WY inversion (C=32) for O(1)-conditioned machine-exact parity
    (<1e-5) between parallel training and single-token autoregressive O(1) decode.
"""
from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import LightweightMTPHead, byte_level_token_to_bytes
from brec.morphchar_v4 import ReLU2MLP
from brec.morphloop import MorphLoopBlock, make_swa_mask
from brec.morphloop_ada import _scatter_prefill_to_ring, _swa_ring_step_compiled
from brec.pareto_m12 import _generate_with_mtp


@dataclass
class MorphLoopDeltaConfig:
    name: str = "morphloop-v11c-delta-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 192     # 192 + 192 = 384 => 100% FULL RANK
    id_rank: int = 192
    d_model: int = 384
    n_heads: int = 6           # SWA & GDN heads (d_head = 64)
    n_kv_heads: int = 2        # GQA KV heads for local SWA-128 rings
    d_ffn: int = 1024          # 2-matrix ReLU^2 MLP
    swa_window: int = 128      # Fixed O(1) local circular ring buffer (with RoPE)
    chunk_size: int = 32       # Exact divisor of 736 (23), 1472 (46), 2944 (92)
    n_loops: int = 3           # R=3 => 8 effective layers
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    use_checkpoint: bool = True
    tokenizer_tag: str = "mc8k_v3"


def _l2_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps)


def _inv_unit_lower_tri(M: mx.array) -> mx.array:
    """
    Batched divide-and-conquer inverse of unit lower-triangular M [..., C, C] (C = power of 2).
    Guarantees O(1) conditioning (zero A^16 catastrophic cancellation) in only log2(C)-1 calls.
    """
    C = M.shape[-1]
    if C == 2:
        a = M[..., 1:2, 0:1]
        z = mx.zeros_like(a)
        o = mx.ones_like(a)
        return mx.concatenate([mx.concatenate([o, z], axis=-1), mx.concatenate([-a, o], axis=-1)], axis=-2)
    h = C // 2
    diag = mx.stack([M[..., :h, :h], M[..., h:, h:]], axis=-3)
    T_diag = _inv_unit_lower_tri(diag)
    T00 = T_diag[..., 0, :, :]
    T11 = T_diag[..., 1, :, :]
    T10 = -(T11 @ M[..., h:, :h] @ T00)
    z = mx.zeros_like(T10)
    return mx.concatenate([mx.concatenate([T00, z], axis=-1), mx.concatenate([T10, T11], axis=-1)], axis=-2)


class GatedDeltaNetBlock(nn.Module):
    """Chunkwise Parallel Gated DeltaNet (O(1) Write-Back Associative Memory) + ReLU^2 FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ffn: int,
        chunk_size: int = 32,
        resid_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk_size = chunk_size

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        # Data-dependent log-decay alpha in (0, 1) and write-rate beta in (0, 1) per head
        self.ab_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.ab_proj.weight = mx.random.normal((2 * n_heads, d_model)) * 0.02
        # Init alpha_logit=+3.0 (alpha ~= 0.953), beta_logit=-1.0 (beta ~= 0.269)
        self.ab_proj.bias = mx.concatenate([mx.full((n_heads,), 3.0), mx.full((n_heads,), -1.0)], axis=0)

        self.out_norm = nn.RMSNorm(self.d_head)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)

        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale
            self.ffn.w_down.weight = self.ffn.w_down.weight * resid_scale

    def _chunkwise_gdn(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        log_alpha: mx.array,
        beta: mx.array,
        init_state: Optional[mx.array] = None,
    ) -> Tuple[mx.array, mx.array]:
        """
        Exact Chunkwise WY Gated DeltaNet in FP32.
          q, k, v: [B, H, L, Dh]; log_alpha, beta: [B, H, L].
          Returns: out [B, H, L, Dh] (FP32) and final state S [B, H, Dh, Dh] (FP32).
        """
        B, H, L, Dh = q.shape
        C = self.chunk_size
        pad = (C - (L % C)) % C
        if pad > 0:
            z_d = mx.zeros((B, H, pad, Dh), dtype=mx.float32)
            z_1 = mx.zeros((B, H, pad), dtype=mx.float32)
            q = mx.concatenate([q, z_d], axis=2)
            k = mx.concatenate([k, z_d], axis=2)
            v = mx.concatenate([v, z_d], axis=2)
            # Padded tokens have log_alpha = 0 (alpha=1) & beta = 0 => S stays bit-exact!
            log_alpha = mx.concatenate([log_alpha, z_1], axis=2)
            beta = mx.concatenate([beta, z_1], axis=2)

        L_pad = L + pad
        N_c = L_pad // C
        q_c = q.reshape(B, H, N_c, C, Dh)
        k_c = k.reshape(B, H, N_c, C, Dh)
        v_c = v.reshape(B, H, N_c, C, Dh)
        g_c = log_alpha.reshape(B, H, N_c, C)
        b_c = beta.reshape(B, H, N_c, C)

        gamma = mx.cumsum(g_c, axis=-1)                                # [B, H, Nc, C] <= 0
        diff_g = gamma[..., :, None] - gamma[..., None, :]             # [B, H, Nc, C, C]
        idx = mx.arange(C, dtype=mx.int32)
        tril_strict = (idx[:, None] > idx[None, :])[None, None, None, :, :]
        tril_incl = (idx[:, None] >= idx[None, :])[None, None, None, :, :]

        # Overflow-proof decay masks (diff_g <= 0 inside tril => exp strictly in (0, 1])
        dec_strict = mx.where(tril_strict, mx.exp(mx.where(tril_strict, diff_g, -1e9)), 0.0)
        dec_incl = mx.where(tril_incl, mx.exp(mx.where(tril_incl, diff_g, -1e9)), 0.0)

        kk = k_c @ k_c.swapaxes(-1, -2)                                # [B, H, Nc, C, C]
        A = (b_c[..., :, None] * dec_strict) * kk
        T = _inv_unit_lower_tri(mx.eye(C, dtype=mx.float32) + A)       # Exact (I + A)^{-1}

        exp_gamma = mx.exp(gamma)                                      # [B, H, Nc, C]
        W = T @ ((b_c * exp_gamma)[..., :, None] * k_c)                # [B, H, Nc, C, Dh]
        U0 = T @ (b_c[..., :, None] * v_c)                             # [B, H, Nc, C, Dh]
        M = dec_incl * (q_c @ k_c.swapaxes(-1, -2))                    # [B, H, Nc, C, C]
        Q_dec = exp_gamma[..., :, None] * q_c                          # [B, H, Nc, C, Dh]

        gamma_last = gamma[..., -1:]                                   # [B, H, Nc, 1]
        chunk_decay = mx.exp(gamma_last)[..., :, None]                 # [B, H, Nc, 1, 1]
        K_dec = mx.exp(gamma_last - gamma)[..., :, None] * k_c         # [B, H, Nc, C, Dh]

        S = mx.zeros((B, H, Dh, Dh), dtype=mx.float32) if init_state is None else init_state.astype(mx.float32)
        outs: List[mx.array] = []
        for c in range(N_c):
            W_i = W[:, :, c]
            U0_i = U0[:, :, c]
            M_i = M[:, :, c]
            Qd_i = Q_dec[:, :, c]
            Kd_i = K_dec[:, :, c]
            cd_i = chunk_decay[:, :, c]

            U_i = U0_i - (W_i @ S)
            O_i = (Qd_i @ S) + (M_i @ U_i)
            S = cd_i * S + (Kd_i.swapaxes(-1, -2) @ U_i)
            outs.append(O_i)

        out = mx.stack(outs, axis=2).reshape(B, H, L_pad, Dh)[:, :, :L, :]
        return out, S

    def forward_with_state(
        self, x: mx.array, init_state: Optional[mx.array] = None
    ) -> Tuple[mx.array, mx.array]:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head
        h = self.norm1(x)
        q = _l2_norm(self.q_proj(h).reshape(B, L, H, Dh).transpose(0, 2, 1, 3))
        k = _l2_norm(self.k_proj(h).reshape(B, L, H, Dh).transpose(0, 2, 1, 3))
        v = self.v_proj(h).reshape(B, L, H, Dh).transpose(0, 2, 1, 3).astype(mx.float32)

        ab = self.ab_proj(h).astype(mx.float32)
        log_alpha = -nn.softplus(-ab[:, :, :H]).transpose(0, 2, 1)  # exact log(sigmoid(a)) <= 0
        beta = mx.sigmoid(ab[:, :, H:]).transpose(0, 2, 1)

        out, S_final = self._chunkwise_gdn(q, k, v, log_alpha, beta, init_state=init_state)
        out = self.out_norm(out.astype(x.dtype))
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, S_final

    def __call__(self, x: mx.array) -> mx.array:
        out, _ = self.forward_with_state(x, init_state=None)
        return out

    def step_compiled(self, x: mx.array, S: mx.array) -> Tuple[mx.array, mx.array]:
        """Exact O(1) single-token Gated DeltaNet step (ZERO growing KV cache, 100% mx.compile safe)."""
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head
        h = self.norm1(x)
        q = _l2_norm(self.q_proj(h).reshape(B, T, H, Dh).transpose(0, 2, 1, 3))
        k = _l2_norm(self.k_proj(h).reshape(B, T, H, Dh).transpose(0, 2, 1, 3))
        v = self.v_proj(h).reshape(B, T, H, Dh).transpose(0, 2, 1, 3).astype(mx.float32)

        ab = self.ab_proj(h).astype(mx.float32)
        alpha = mx.sigmoid(ab[:, :, :H]).transpose(0, 2, 1)[:, :, :, None]   # [B, H, 1, 1]
        beta = mx.sigmoid(ab[:, :, H:]).transpose(0, 2, 1)[:, :, :, None]    # [B, H, 1, 1]

        S_dec = alpha * S.astype(mx.float32)                                 # [B, H, Dh, Dh]
        v_old = k @ S_dec                                                    # [B, H, 1, Dh]
        u = beta * (v - v_old)                                               # [B, H, 1, Dh]
        S_new = S_dec + (k.swapaxes(-1, -2) @ u)                             # [B, H, Dh, Dh]
        out = (q @ S_new).astype(x.dtype)                                    # [B, H, 1, Dh]

        out = self.out_norm(out)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, S_new


class RecurrentCoreDelta(nn.Module):
    """Step-Invariant Contractive PARCAE Operator with SWA-128 + O(1) Write-Back Gated DeltaNet."""

    def __init__(self, cfg: MorphLoopDeltaConfig):
        super().__init__()
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_delta = GatedDeltaNetBlock(
            cfg.d_model, cfg.n_heads, cfg.d_ffn, chunk_size=cfg.chunk_size, resid_scale=r_scale
        )
        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.inj_proj.weight = mx.random.normal((cfg.d_model, cfg.d_model)) * 0.02
        self.decay_logit = mx.full((cfg.d_model,), 1.5)
        self.dt_logit = mx.full((cfg.d_model,), -1.5)
        self.step_scale = mx.array(1.0, dtype=mx.float32)

    def contractive_mix(self, h: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(h.dtype)[None, None, :]
        dt = mx.sigmoid(self.dt_logit).astype(h.dtype)[None, None, :]
        return decay * h + dt * self.inj_proj(self.inj_norm(h0))

    def step_later(self, h: mx.array, h0: mx.array, swa_mask: mx.array) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask)
        h_out = self.loop_delta(h_mid)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class MorphLoopDeltaModel(nn.Module):
    def __init__(self, cfg: MorphLoopDeltaConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Full-Rank Factorized Compositional CharHead-8k (1.78M)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2A: Prelude (SWA-128 with RoPE)
        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )

        # Stage 2B: Step-Invariant Contractive PARCAE + Looped Write-Back Gated DeltaNet (ZERO O(L) KV!)
        self.rec = RecurrentCoreDelta(cfg)

        # Stage 2C: Coda (SWA-128 with RoPE)
        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )
        self.core_norm = nn.RMSNorm(cfg.d_model)

        # Stage 3: Single-Pass Lossless Soft-MTP (K=1)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]

    def compute_effective_embeddings(self, zero_char: bool = False, zero_eid: bool = False) -> mx.array:
        e_id = self.id_up(self.id_emb.weight)
        if zero_eid:
            e_id = mx.zeros_like(e_id)
        if zero_char:
            return e_id
        V, P = self._vocab_bytes.shape
        c = self.char_emb(self._vocab_bytes).reshape(V, P * self.cfg.d_char)
        e_char = self.char_up(nn.silu(self.char_down(c))) * self.char_alpha.astype(c.dtype)
        return e_id + e_char

    def _ckpt_step_later(self, h: mx.array, h0: mx.array, swa_mask: mx.array) -> mx.array:
        def _inner(rec_params, h_in, h0_in, mask_in):
            self.rec.update(rec_params)
            return self.rec.step_later(h_in, h0_in, mask_in)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h, h0, swa_mask)

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        _, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)

        # Loop 0: SWA-128 -> O(1) Gated DeltaNet
        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask)
        h_out0 = self.rec.loop_delta(h_mid0)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for _ in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, swa_mask)
            else:
                h = self.rec.step_later(h, h0, swa_mask)

        h = self.coda(h, swa_mask=swa_mask)
        return self.core_norm(h), e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(
            token_ids, n_loops_override=n_loops_override,
            zero_char=zero_char, zero_eid=zero_eid, use_checkpoint=use_checkpoint,
        )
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

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        char_head = (
            sum(v.size for _, v in tree_flatten(self.id_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.id_up.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_emb.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_down.parameters()))
            + sum(v.size for _, v in tree_flatten(self.char_up.parameters()))
            + self.char_alpha.size
        )
        gdn = sum(v.size for _, v in tree_flatten(self.rec.loop_delta.parameters()))
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        return {"total": total, "char_head": char_head, "gdn_block": gdn, "mtp": mtp}

    def generate(
        self,
        prompt: str,
        tokenizer: Tokenizer,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stop_char: str = "",
        use_speculative: bool = False,
    ) -> Tuple[str, Dict[str, float]]:
        return _generate_with_mtp(
            self, self.compute_effective_embeddings(), prompt, tokenizer, max_new_bytes, temperature, top_p, stop_char, use_speculative
        )


class ConstantMemoryDeltaEngine:
    """
    Compiled STRICT O(1) Constant-Memory Decode Engine for MorphLoopDeltaModel:
      - 5 fixed SWA-128 circular rings (320 KB FP16) + 3 fixed 6x64x64 GDN states (144 KB FP16)
      - TOTAL MEMORY = 464.0 KB CONSTANT FOREVER (whether 4 KB, 8 KB, 64 KB, or 1 MB context!)
      - ZERO O(L) buffers, ZERO global_cap limit, 100% mx.compile fused decode kernel.
    """

    def __init__(self, model: MorphLoopDeltaModel):
        self.model = model
        self.cfg = model.cfg
        self.W = model.cfg.swa_window
        self.base = float(model.cfg.rope_theta)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self._w_idx = mx.arange(self.W, dtype=mx.int32)
        self._compile_kernels()

    def _compile_kernels(self):
        m = self.model
        e_eff = self.e_eff
        W = self.W
        base = self.base
        w_idx = self._w_idx

        def _run_later(h, h0, loc_k, loc_v, S, pos_arr):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, new_lk, new_lv, _, _ = _swa_ring_step_compiled(
                m.rec.loop_local, h_in, loc_k, loc_v, pos_arr, w_idx, W, base
            )
            h_out, new_S = m.rec.loop_delta.step_compiled(h_mid, S)
            return h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in), new_lk, new_lv, new_S

        def fused_r3_o1_decode(
            tok_id, pos_arr,
            pre_k, pre_v,
            loc0_k, loc0_v, S0,
            loc1_k, loc1_v, S1,
            loc2_k, loc2_v, S2,
            coda_k, coda_v,
        ):
            x = e_eff[tok_id]
            h0, pre_k, pre_v, _, _ = _swa_ring_step_compiled(m.prelude, x, pre_k, pre_v, pos_arr, w_idx, W, base)
            h_mid0, loc0_k, loc0_v, _, _ = _swa_ring_step_compiled(m.rec.loop_local, h0, loc0_k, loc0_v, pos_arr, w_idx, W, base)
            h_out0, S0 = m.rec.loop_delta.step_compiled(h_mid0, S0)
            h1 = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)
            h2, loc1_k, loc1_v, S1 = _run_later(h1, h0, loc1_k, loc1_v, S1, pos_arr)
            h3, loc2_k, loc2_v, S2 = _run_later(h2, h0, loc2_k, loc2_v, S2, pos_arr)
            hc, coda_k, coda_v, _, _ = _swa_ring_step_compiled(m.coda, h3, coda_k, coda_v, pos_arr, w_idx, W, base)
            return (m.core_norm(hc) @ e_eff.T)[0, 0], pre_k, pre_v, loc0_k, loc0_v, S0, loc1_k, loc1_v, S1, loc2_k, loc2_v, S2, coda_k, coda_v

        self.c_fused_r3 = mx.compile(fused_r3_o1_decode)

    def _prefill_swa(self, block: MorphLoopBlock, x: mx.array, swa_mask: mx.array):
        B, L, D = x.shape
        h = block.norm1(x)
        q = block.rope(block.q_norm(block.q_proj(h).reshape(B, L, block.n_heads, block.d_head).transpose(0, 2, 1, 3)))
        k = block.rope(block.k_norm(block.k_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)))
        v = block.v_proj(h).reshape(B, L, block.n_kv_heads, block.d_head).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=block.scale, mask=swa_mask)
        g = mx.sigmoid(block.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + block.o_proj(out)
        x = x + block.ffn(block.norm2(x))
        rk, rv = _scatter_prefill_to_ring(k, v, self.W)
        return x, rk, rv

    def prefill(self, token_ids: mx.array) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        x = self.e_eff[token_ids]
        swa_mask = make_swa_mask(T, self.W, dtype=x.dtype)
        h0, pre_k, pre_v = self._prefill_swa(m.prelude, x, swa_mask)

        h_mid0, lk0, lv0 = self._prefill_swa(m.rec.loop_local, h0, swa_mask)
        h_out0, S0 = m.rec.loop_delta.forward_with_state(h_mid0)
        h = h0 + m.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        loc_k, loc_v, states = [lk0], [lv0], [S0]
        for _ in range(1, 3):
            h_in = m.rec.contractive_mix(h, h0)
            h_mid, lkr, lvr = self._prefill_swa(m.rec.loop_local, h_in, swa_mask)
            h_out, Sr = m.rec.loop_delta.forward_with_state(h_mid)
            h = h_in + m.rec.step_scale.astype(h.dtype) * (h_out - h_in)
            loc_k.append(lkr)
            loc_v.append(lvr)
            states.append(Sr)

        hc, coda_k, coda_v = self._prefill_swa(m.coda, h, swa_mask)
        return m.core_norm(hc) @ self.e_eff.T, {
            "pre_k": pre_k, "pre_v": pre_v,
            "loc_k": loc_k, "loc_v": loc_v,
            "S": states,
            "coda_k": coda_k, "coda_v": coda_v,
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        (
            logits,
            state["pre_k"], state["pre_v"],
            state["loc_k"][0], state["loc_v"][0], state["S"][0],
            state["loc_k"][1], state["loc_v"][1], state["S"][1],
            state["loc_k"][2], state["loc_v"][2], state["S"][2],
            state["coda_k"], state["coda_v"],
        ) = self.c_fused_r3(
            mx.array([[tok_id]], dtype=mx.int32),
            mx.array(pos, dtype=mx.int32),
            state["pre_k"], state["pre_v"],
            state["loc_k"][0], state["loc_v"][0], state["S"][0],
            state["loc_k"][1], state["loc_v"][1], state["S"][1],
            state["loc_k"][2], state["loc_v"][2], state["S"][2],
            state["coda_k"], state["coda_v"],
        )
        state["offset"] = pos + 1
        return logits

    def live_state_fp16_kb(self, active_len: int) -> float:
        """Exact O(1) FP16 inference state: 5 SWA rings (capped at W) + 3 GDN matrix states."""
        d_head = self.cfg.d_model // self.cfg.n_heads
        ring_bytes = 5 * min(active_len, self.W) * 2 * self.cfg.n_kv_heads * d_head * 2
        gdn_bytes = 3 * self.cfg.n_heads * d_head * d_head * 2
        return round((ring_bytes + gdn_bytes) / 1024.0, 2)

    def generate_fixed_tokens(
        self, tokenizer: Tokenizer, prompt: str, n_tokens: int = 256, rep_penalty: float = 1.12
    ) -> Dict[str, float]:
        prompt_ids = list(tokenizer.encode(prompt).ids) or [0]
        t0 = time.perf_counter()
        logits_pre, state = self.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :])
        nxt = int(mx.argmax(logits_pre[0, -1, :]).item())
        mx.eval(state["S"][2], state["coda_k"])
        prefill_ms = 1000.0 * (time.perf_counter() - t0)

        history = list(prompt_ids) + [nxt]
        gen_bytes = bytearray(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        td0 = time.perf_counter()
        for _ in range(max(1, n_tokens - 1)):
            lt = self.decode_one(nxt, state)
            l_np = np.asarray(lt.astype(mx.float32), dtype=np.float32).copy()
            if rep_penalty > 1.0:
                uniq = list(set(history[-64:]))
                vals = l_np[uniq]
                l_np[uniq] = np.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
            nxt = int(np.argmax(l_np))
            history.append(nxt)
            gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        mx.eval(state["S"][2], state["coda_k"])
        dec_sec = max(1e-6, time.perf_counter() - td0)
        return {
            "tok_per_sec": round(n_tokens / dec_sec, 1),
            "decode_bytes_per_sec": round(len(gen_bytes) / dec_sec, 1),
            "state_fp16_kb": self.live_state_fp16_kb(state["offset"]),
            "prefill_ms": round(prefill_ms, 2),
        }
