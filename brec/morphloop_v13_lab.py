"""
Milestone 28 (BReC-v13 Ablation Lab Models):
  1. MorphLoopV13BCanonVResModel:
       Exact BReC-v12.1-Fast + Canon-k4 residual depthwise causal convs (Allen-Zhu, NeurIPS '25)
       + Cross-Layer Value Residuals (ResFormer-style V0 from Prelude mixed into Local/Global/Coda).
       Zero extra attention KV bytes, +12.3K params, 100% fused Metal slice ops.
  2. MorphLoopV13DmHCModel:
       Exact BReC-v12.1-Fast + DeepSeek mHC (n=2 Manifold-Constrained Dual-Stream Residuals)
       inside the recurrent core using exact algebraic 2x2 Birkhoff polytope projection:
         H_res = [[p, 1-p], [1-p, p]], p = sigmoid(z)
       Preserves exact 1x Attention & FFN FLOPs and exact spectral norm <= 1.
"""
import math
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import LightweightMTPHead
from brec.morphchar_v4 import ReLU2MLP
from brec.morphloop import MorphLoopBlock, make_swa_mask
from brec.morphloop_v12_1 import MorphLoopV121Config
from brec.morphloop_v12_1_fast import NoPEGlobalSSMaxSinkFastBlock
from brec.pareto_m12 import _generate_with_mtp


# ======================================================================================
# LAB B: Canon-k4 Residual Depthwise Causal Convolution + Cross-Layer Value Residual
# ======================================================================================

class CausalCanonK4(nn.Module):
    """Exact residual depthwise causal conv (k=4, linear, zero-init -> exact identity at step 0)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.w = mx.zeros((4, d_model), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        hp = mx.pad(x, [(0, 0), (3, 0), (0, 0)])
        w = self.w.astype(x.dtype)
        return (
            x
            + hp[:, 3:, :] * w[0]
            + hp[:, 2:-1, :] * w[1]
            + hp[:, 1:-2, :] * w[2]
            + hp[:, :-3, :] * w[3]
        )


class MorphLoopCanonVResBlock(nn.Module):
    """SWA-128 RoPE block with Canon-A (pre-attn), Canon-C (pre-FFN), and optional V0 Value Residual."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        rope_theta: float = 10000.0,
        resid_scale: float = 1.0,
        use_v_res: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.use_v_res = use_v_res

        self.norm1 = nn.RMSNorm(d_model)
        self.canon_a = CausalCanonK4(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head)
        self.k_norm = nn.RMSNorm(self.d_head)
        self.rope = nn.RoPE(self.d_head, traditional=False, base=rope_theta)
        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        if use_v_res:
            self.v_res_logit = mx.full((1, n_kv_heads, 1, 1), -2.0, dtype=mx.float32)

        self.norm2 = nn.RMSNorm(d_model)
        self.canon_c = CausalCanonK4(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)

        if resid_scale != 1.0:
            self.o_proj.weight = self.o_proj.weight * resid_scale
            self.ffn.w_down.weight = self.ffn.w_down.weight * resid_scale

    def __call__(
        self,
        x: mx.array,
        swa_mask: mx.array,
        v0: Optional[mx.array] = None,
        return_v: bool = False,
    ):
        B, L, D = x.shape
        h = self.canon_a(self.norm1(x))
        q = self.rope(self.q_norm(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)))
        k = self.rope(self.k_norm(self.k_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)))
        v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
        v_raw = v
        if self.use_v_res and v0 is not None:
            lam = mx.sigmoid(self.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=swa_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.canon_c(self.norm2(x)))
        if return_v:
            return x, v_raw
        return x


class NoPEGlobalSSMaxSinkCanonBlock(NoPEGlobalSSMaxSinkFastBlock):
    """Hoisted SSMax-Sink Global-NoPE block upgraded with Canon-A (pre-Q) and Canon-C (pre-FFN)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int, resid_scale: float = 1.0):
        super().__init__(d_model, n_heads, n_kv_heads, d_ffn, resid_scale=resid_scale)
        self.canon_a = CausalCanonK4(d_model)
        self.canon_c = CausalCanonK4(d_model)

    def forward_hoisted(
        self, x: mx.array, k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array
    ) -> mx.array:
        B, L, D = x.shape
        h = self.canon_a(self.norm1(x))
        q = self.q_norm(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        q = q * (1.0 + nn.softplus(self.ssmax_s) * log_pos).astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scale, mask=g_mask)
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        return x + self.ffn(self.canon_c(self.norm2(x)))


class RecurrentCoreV13B(nn.Module):
    def __init__(self, cfg: MorphLoopV121Config):
        super().__init__()
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            rope_theta=cfg.rope_theta, resid_scale=r_scale, use_v_res=True,
        )
        self.loop_global = NoPEGlobalSSMaxSinkCanonBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale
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

    def step_later_hoisted(
        self, h: mx.array, h0: mx.array, v0: mx.array,
        k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array, swa_mask: mx.array,
    ) -> mx.array:
        h_in = self.contractive_mix(h, h0)
        h_mid = self.loop_local(h_in, swa_mask=swa_mask, v0=v0)
        h_out = self.loop_global.forward_hoisted(h_mid, k_all, v_all, g_mask, log_pos)
        return h_in + self.step_scale.astype(h.dtype) * (h_out - h_in)


class MorphLoopV13BCanonVResModel(nn.Module):
    """Lab B: Clean BReC-v12.1-Fast + Canon-k4 + Cross-Layer Value Residuals."""

    def __init__(self, cfg: MorphLoopV121Config, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)
        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        self.prelude = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, rope_theta=cfg.rope_theta, use_v_res=False
        )
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)
        self.global_v_res_logit = mx.full((1, cfg.n_kv_heads, 1, 1), -2.0, dtype=mx.float32)

        self.rec = RecurrentCoreV13B(cfg)
        self.coda = MorphLoopCanonVResBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, rope_theta=cfg.rope_theta, use_v_res=True
        )
        self.core_norm = nn.RMSNorm(cfg.d_model)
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

    def _build_global_kv_nope(self, h_src: mx.array, v0: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3))
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        lam = mx.sigmoid(self.global_v_res_logit).astype(v.dtype)
        v = (1.0 - lam) * v + lam * v0
        return k, v

    def _ckpt_step_later(self, h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(rec_params, h_in, h0_in, v0_in, ka, va, gm, lp, sm):
            self.rec.update(rec_params)
            return self.rec.step_later_hoisted(h_in, h0_in, v0_in, ka, va, gm, lp, sm)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0, v0 = self.prelude(x, swa_mask=swa_mask, return_v=True)

        h_mid0 = self.rec.loop_local(h0, swa_mask=swa_mask, v0=v0)
        gk, gv = self._build_global_kv_nope(h_mid0, v0)

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(gk.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(gv.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        h_out0 = lg.forward_hoisted(h_mid0, k_all, v_all, g_mask, log_pos)
        h = h0 + self.rec.step_scale.astype(h0.dtype) * (h_out0 - h0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for _ in range(1, n_loops):
            if do_ckpt:
                h = self._ckpt_step_later(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                h = self.rec.step_later_hoisted(h, h0, v0, k_all, v_all, g_mask, log_pos, swa_mask)

        h = self.coda(h, swa_mask=swa_mask, v0=v0)
        return self.core_norm(h), e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(self, token_ids: mx.array, tok_byte_lens: mx.array, include_mtp: bool = True, n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None):
        h, e_eff = self.forward_hidden(token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint)
        targets = token_ids[:, 1:]
        ce_ntp = nn.losses.cross_entropy(h[:, :-1, :] @ e_eff.T, targets, reduction="none").astype(mx.float32)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = mx.sum(ce_ntp) / (n_bytes * math.log(2.0))
        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    total_loss = total_loss + per_w * nn.losses.cross_entropy(
                        head(h[:, :-shift, :]) @ e_eff.T, token_ids[:, shift:], reduction="mean"
                    ).astype(mx.float32)
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self) -> Dict[str, int]:
        return {"total": sum(v.size for _, v in tree_flatten(self.parameters()))}

    def generate(self, prompt: str, tokenizer: Tokenizer, max_new_bytes: int = 128, temperature: float = 0.0, top_p: float = 0.9, stop_char: str = "", use_speculative: bool = False):
        return _generate_with_mtp(self, self.compute_effective_embeddings(), prompt, tokenizer, max_new_bytes, temperature, top_p, stop_char, use_speculative)


# ======================================================================================
# LAB D: DeepSeek mHC (n=2 Manifold-Constrained Dual-Stream Residual Core)
# ======================================================================================

class MHCMixer2(nn.Module):
    """
    Exact n=2 Manifold-Constrained Hyper-Connection Mixer (DeepSeek mHC, arXiv:2512.24880).
      - H_res = [[p, 1-p], [1-p, p]], p = sigmoid(z): EXACT closed-form projection onto the
        2x2 Birkhoff polytope (doubly stochastic: every row & column sums to 1.0, ||H_res||_2 <= 1).
      - H_pre = sigmoid(...) (non-negative 2->1 read, 1x sublayer FLOPs).
      - H_post = 2 * sigmoid(...) (non-negative 1->2 write).
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.ctrl_norm = nn.RMSNorm(d_model)
        self.pre_proj = nn.Linear(d_model, 2, bias=False)
        self.pre_proj.weight = mx.random.normal((2, d_model)) * 0.01
        self.pre_bias = mx.zeros((2,), dtype=mx.float32)

        self.post_proj = nn.Linear(d_model, 2, bias=False)
        self.post_proj.weight = mx.random.normal((2, d_model)) * 0.01
        self.post_bias = mx.zeros((2,), dtype=mx.float32)

        self.res_proj = nn.Linear(d_model, 1, bias=False)
        self.res_proj.weight = mx.random.normal((1, d_model)) * 0.01
        self.res_bias = mx.array([2.0], dtype=mx.float32)  # p_stay ~= 0.88 at init

    def read_and_mix(self, H: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
        # H: (B, L, 2, D)
        u = self.ctrl_norm(0.5 * (H[:, :, 0, :] + H[:, :, 1, :]))
        h_pre = mx.sigmoid(self.pre_proj(u) + self.pre_bias.astype(u.dtype))          # (B, L, 2)
        h_post = 2.0 * mx.sigmoid(self.post_proj(u) + self.post_bias.astype(u.dtype)) # (B, L, 2)
        p_stay = mx.sigmoid(self.res_proj(u) + self.res_bias.astype(u.dtype))         # (B, L, 1)
        p_swap = 1.0 - p_stay

        x_in = h_pre[:, :, 0:1] * H[:, :, 0, :] + h_pre[:, :, 1:2] * H[:, :, 1, :]
        hm0 = p_stay * H[:, :, 0, :] + p_swap * H[:, :, 1, :]
        hm1 = p_swap * H[:, :, 0, :] + p_stay * H[:, :, 1, :]
        return x_in, mx.stack([hm0, hm1], axis=2), h_post

    def write_back(self, H_mixed: mx.array, h_post: mx.array, delta: mx.array) -> mx.array:
        o0 = H_mixed[:, :, 0, :] + h_post[:, :, 0:1] * delta
        o1 = H_mixed[:, :, 1, :] + h_post[:, :, 1:2] * delta
        return mx.stack([o0, o1], axis=2)


class RecurrentCoreV13DmHC(nn.Module):
    def __init__(self, cfg: MorphLoopV121Config):
        super().__init__()
        r_scale = 1.0 / math.sqrt(float(max(1, cfg.n_loops)))
        self.loop_local = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn,
            is_pinned_global=False, rope_theta=cfg.rope_theta, resid_scale=r_scale,
        )
        self.loop_global = NoPEGlobalSSMaxSinkFastBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, resid_scale=r_scale,
        )
        self.mhc_local = MHCMixer2(cfg.d_model)
        self.mhc_global = MHCMixer2(cfg.d_model)

        self.inj_norm = nn.RMSNorm(cfg.d_model)
        self.inj_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.inj_proj.weight = mx.random.normal((cfg.d_model, cfg.d_model)) * 0.02
        self.decay_logit = mx.full((cfg.d_model,), 1.5)
        self.dt_logit = mx.full((cfg.d_model,), -1.5)
        self.step_scale = mx.array(1.0, dtype=mx.float32)

    def contractive_mix_streams(self, H: mx.array, h0: mx.array) -> mx.array:
        decay = mx.sigmoid(self.decay_logit).astype(H.dtype)[None, None, None, :]
        dt = mx.sigmoid(self.dt_logit).astype(H.dtype)[None, None, None, :]
        inj = self.inj_proj(self.inj_norm(h0))[:, :, None, :]
        return decay * H + dt * inj

    def step_later_hoisted(
        self, H: mx.array, h0: mx.array,
        k_all: mx.array, v_all: mx.array, g_mask: mx.array, log_pos: mx.array, swa_mask: mx.array,
    ) -> mx.array:
        H_in = self.contractive_mix_streams(H, h0)
        x_loc, Hm_loc, hp_loc = self.mhc_local.read_and_mix(H_in)
        d_loc = self.loop_local(x_loc, swa_mask=swa_mask) - x_loc
        H_mid = self.mhc_local.write_back(Hm_loc, hp_loc, d_loc)

        x_glb, Hm_glb, hp_glb = self.mhc_global.read_and_mix(H_mid)
        d_glb = self.loop_global.forward_hoisted(x_glb, k_all, v_all, g_mask, log_pos) - x_glb
        H_out = self.mhc_global.write_back(Hm_glb, hp_glb, d_glb)
        return H_in + self.step_scale.astype(H.dtype) * (H_out - H_in)


class MorphLoopV13DmHCModel(nn.Module):
    """Lab D: Clean BReC-v12.1-Fast + n=2 Manifold-Constrained Hyper-Connections in Recurrent Core."""

    def __init__(self, cfg: MorphLoopV121Config, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)
        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        self.prelude = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )
        d_head = cfg.d_model // cfg.n_heads
        self.global_kv_norm = nn.RMSNorm(cfg.d_model)
        self.global_k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * d_head, bias=False)
        self.global_k_norm = nn.RMSNorm(d_head)

        self.rec = RecurrentCoreV13DmHC(cfg)
        self.stream_merge = mx.zeros((2,), dtype=mx.float32)
        self.coda = MorphLoopBlock(
            cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, is_pinned_global=False, rope_theta=cfg.rope_theta
        )
        self.core_norm = nn.RMSNorm(cfg.d_model)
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

    def _build_global_kv_nope(self, h_src: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = h_src.shape
        d_head = self.cfg.d_model // self.cfg.n_heads
        hn = self.global_kv_norm(h_src)
        k = self.global_k_norm(self.global_k_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3))
        v = self.global_v_proj(hn).reshape(B, T, self.cfg.n_kv_heads, d_head).transpose(0, 2, 1, 3)
        return k, v

    def _ckpt_step_later(self, H, h0, k_all, v_all, g_mask, log_pos, swa_mask):
        def _inner(rec_params, H_in, h0_in, ka, va, gm, lp, sm):
            self.rec.update(rec_params)
            return self.rec.step_later_hoisted(H_in, h0_in, ka, va, gm, lp, sm)
        return mx.checkpoint(_inner)(self.rec.trainable_parameters(), H, h0, k_all, v_all, g_mask, log_pos, swa_mask)

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        n_loops_override: Optional[int] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        use_checkpoint: Optional[bool] = None,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        swa_mask = make_swa_mask(L, self.cfg.swa_window, dtype=x.dtype)
        h0 = self.prelude(x, swa_mask=swa_mask)
        H0 = mx.stack([h0, h0], axis=2)

        # Loop 0: mHC-local -> Depth-2 Global-NoPE KV from x_glb0 -> mHC-global
        x_loc0, Hm_loc0, hp_loc0 = self.rec.mhc_local.read_and_mix(H0)
        d_loc0 = self.rec.loop_local(x_loc0, swa_mask=swa_mask) - x_loc0
        H_mid0 = self.rec.mhc_local.write_back(Hm_loc0, hp_loc0, d_loc0)

        x_glb0, Hm_glb0, hp_glb0 = self.rec.mhc_global.read_and_mix(H_mid0)
        gk, gv = self._build_global_kv_nope(x_glb0)

        lg = self.rec.loop_global
        sk = mx.broadcast_to(lg.sink_k.astype(gk.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        sv = mx.broadcast_to(lg.sink_v.astype(gv.dtype), (B, lg.n_kv_heads, 1, lg.d_head))
        k_all = mx.concatenate([sk, gk], axis=2)
        v_all = mx.concatenate([sv, gv], axis=2)

        row = mx.arange(L, dtype=mx.int32)[:, None]
        col = mx.arange(L + 1, dtype=mx.int32)[None, :]
        zero = mx.array(0.0, dtype=x.dtype)
        neg = mx.array(-1e9, dtype=x.dtype)
        g_mask = mx.where(col <= (row + 1), zero, neg)[None, None, :, :]
        log_pos = mx.log1p(mx.arange(L, dtype=mx.float32)[None, None, :, None] / 128.0)

        d_glb0 = lg.forward_hoisted(x_glb0, k_all, v_all, g_mask, log_pos) - x_glb0
        H_out0 = self.rec.mhc_global.write_back(Hm_glb0, hp_glb0, d_glb0)
        H = H0 + self.rec.step_scale.astype(H0.dtype) * (H_out0 - H0)

        n_loops = self.cfg.n_loops if n_loops_override is None else int(n_loops_override)
        do_ckpt = self.cfg.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        for _ in range(1, n_loops):
            if do_ckpt:
                H = self._ckpt_step_later(H, h0, k_all, v_all, g_mask, log_pos, swa_mask)
            else:
                H = self.rec.step_later_hoisted(H, h0, k_all, v_all, g_mask, log_pos, swa_mask)

        wm = mx.softmax(self.stream_merge).astype(H.dtype)
        h_merged = wm[0] * H[:, :, 0, :] + wm[1] * H[:, :, 1, :]
        h = self.coda(h_merged, swa_mask=swa_mask)
        return self.core_norm(h), e_eff

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None, n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint)
        return h @ e_eff.T

    def compute_loss(self, token_ids: mx.array, tok_byte_lens: mx.array, include_mtp: bool = True, n_loops_override: Optional[int] = None, use_checkpoint: Optional[bool] = None):
        h, e_eff = self.forward_hidden(token_ids, n_loops_override=n_loops_override, use_checkpoint=use_checkpoint)
        targets = token_ids[:, 1:]
        ce_ntp = nn.losses.cross_entropy(h[:, :-1, :] @ e_eff.T, targets, reduction="none").astype(mx.float32)
        n_bytes = mx.maximum(mx.sum(tok_byte_lens[targets].astype(mx.float32)), 1.0)
        total_loss = mx.mean(ce_ntp)
        exact_bpb = mx.sum(ce_ntp) / (n_bytes * math.log(2.0))
        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    total_loss = total_loss + per_w * nn.losses.cross_entropy(
                        head(h[:, :-shift, :]) @ e_eff.T, token_ids[:, shift:], reduction="mean"
                    ).astype(mx.float32)
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self) -> Dict[str, int]:
        return {"total": sum(v.size for _, v in tree_flatten(self.parameters()))}

    def generate(self, prompt: str, tokenizer: Tokenizer, max_new_bytes: int = 128, temperature: float = 0.0, top_p: float = 0.9, stop_char: str = "", use_speculative: bool = False):
        return _generate_with_mtp(self, self.compute_effective_embeddings(), prompt, tokenizer, max_new_bytes, temperature, top_p, stop_char, use_speculative)
