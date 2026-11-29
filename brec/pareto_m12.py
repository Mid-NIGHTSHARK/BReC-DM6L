"""
Milestone 12 Pareto Models (Zero Edits to Prior Milestones):
  1. MorphCharV4TinyModel (BReC-v8.1: 6.74M params = 0.35x of B0!):
       - Full-Rank Factorized Compositional CharHead-8k (id_rank=128 + char_hidden=128 = 256, 1.16M)
       - 8-Layer QK-RMSNorm + Per-Head Attention-Gated + ReLU^2(1024) + 2:1 Shared-KV Core (5.52M)
       - Single-Pass Lossless Soft-MTP (K=1, 0.07M)
       - Targets < 3.3 GB FP32 RAM, < 1.8 GB BF16, 2.76M Act/B (0.44x of B0), > 145K B/s!
  2. DenseB0MuonRef (19.03M params — exact Base-Fair-20M 16k BPE architecture):
       - Runs under the exact same Moonlight-Scaled Muon + 50.33 MB cosine schedule +
         exact-byte BPB ruler for a 100% honest, confounder-free apples-to-apples control.
"""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.modules import SwiGLU
from brec.morphchar import LightweightMTPHead, byte_level_token_to_bytes
from brec.morphchar_v4 import ReLU2MLP


@dataclass
class MorphCharTinyConfig:
    name: str = "morphchar-v4-7m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 128   # 128 + 128 = 256 => 100% FULL RANK!
    id_rank: int = 128
    d_model: int = 256
    n_layers: int = 8
    n_heads: int = 4
    n_kv_heads: int = 2      # d_head = 64 (power-of-2 Metal SIMD optimal)
    d_ffn: int = 1024        # 2-matrix ReLU^2 MLP
    kv_share_every: int = 2  # 4 KV banks => 0.55x of B0 KV-cache
    use_qk_norm: bool = True # Moonlight/Kimi Muon attention-logit stabilizer
    seq_len: int = 736
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v3"


@dataclass
class DenseB0RefConfig:
    name: str = "b0-fair-20m-muon"
    vocab_size: int = 16384
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ffn: int = 1024        # Standard 3-matrix SwiGLU (exact Base-Fair-20M spec)
    seq_len: int = 672
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5


class QKNormGatedSharedGQABlock(nn.Module):
    """QK-RMSNorm + Per-Head Attention Output Gate + 2:1 Shared-KV GQA + ReLU^2 MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        is_shared_kv: bool = False,
        use_qk_norm: bool = True,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.is_shared_kv = is_shared_kv
        self.use_qk_norm = use_qk_norm

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head) if use_qk_norm else None
        if not is_shared_kv:
            self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.k_norm = nn.RMSNorm(self.d_head) if use_qk_norm else None
        else:
            self.k_proj = None
            self.v_proj = None
            self.k_norm = None

        self.attn_gate = nn.Linear(d_model, n_heads, bias=True)
        self.attn_gate.bias = mx.full((n_heads,), 2.0)

        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.rope = nn.RoPE(self.d_head, traditional=False, base=rope_theta)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = ReLU2MLP(d_model, d_ffn)

    def __call__(
        self,
        x: mx.array,
        shared_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = self.rope(q)

        if not self.is_shared_kv:
            k = self.k_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            if self.k_norm is not None:
                k = self.k_norm(k)
            k = self.rope(k)
            v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            kv = (k, v)
        else:
            assert shared_kv is not None
            k, v = shared_kv
            kv = shared_kv

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        g = mx.sigmoid(self.attn_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        out = (out * g).transpose(0, 2, 1, 3).reshape(B, L, D)

        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, kv


class StandardGQABlock(nn.Module):
    """Exact Base-Fair-20M Transformer Block (GQA + RoPE + SwiGLU)."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ffn: int, rope_theta: float = 10000.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.rope = nn.RoPE(self.d_head, traditional=False, base=rope_theta)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ffn)

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.rope(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        k = self.rope(self.k_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3))
        v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


def _sample_logits(logits: mx.array, temperature: float, top_p: float) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits).item())
    probs = mx.softmax(logits.astype(mx.float32) / temperature)
    mx.eval(probs)
    p_np = np.asarray(probs, dtype=np.float64)
    p_np /= p_np.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(-p_np)
        cdf = np.cumsum(p_np[order])
        cut = int(np.searchsorted(cdf, top_p)) + 1
        keep = order[: max(1, cut)]
        sub = p_np[keep]
        sub /= sub.sum()
        return int(np.random.choice(keep, p=sub))
    return int(np.random.choice(len(p_np), p=p_np))


def _generate_with_mtp(
    model,
    e_eff: mx.array,
    prompt: str,
    tokenizer: Tokenizer,
    max_new_bytes: int,
    temperature: float,
    top_p: float,
    stop_char: str,
    use_speculative: bool,
) -> Tuple[str, Dict[str, float]]:
    mx.eval(e_eff)
    ids = list(tokenizer.encode(prompt).ids[-model.cfg.seq_len :])
    if not ids:
        ids = [0]
    gen_bytes = bytearray()
    passes = 0
    toks_emitted = 0
    stop_b = stop_char.encode("utf-8") if stop_char else b""

    def _append_tok(tid: int) -> bool:
        nonlocal toks_emitted
        raw_b = byte_level_token_to_bytes(tokenizer.id_to_token(tid))
        ids.append(tid)
        toks_emitted += 1
        if stop_b and stop_b in raw_b:
            cut = raw_b.index(stop_b)
            gen_bytes.extend(raw_b[:cut])
            return True
        gen_bytes.extend(raw_b)
        return len(gen_bytes) >= max_new_bytes

    if use_speculative and temperature <= 0.0 and model.cfg.mtp_heads > 0:
        x0 = mx.array(ids[-model.cfg.seq_len :], dtype=mx.int32)[None, :]
        h0, _ = model.forward_hidden(x0, e_eff=e_eff)
        h_last = h0[:, -1:, :]
        d0 = int(mx.argmax((h_last @ e_eff.T)[0, 0]).item())
        drafts = [d0] + [int(mx.argmax((head(h_last) @ e_eff.T)[0, 0]).item()) for head in model.mtp_heads]
        passes += 1

        while len(gen_bytes) < max_new_bytes:
            D = len(drafts)
            ver_ctx = (ids + drafts)[-model.cfg.seq_len :]
            xv = mx.array(ver_ctx, dtype=mx.int32)[None, :]
            hv, _ = model.forward_hidden(xv, e_eff=e_eff)
            hv_tail = hv[:, -D:, :]
            v_preds = mx.argmax((hv_tail @ e_eff.T)[0], axis=-1).tolist()
            passes += 1

            n_acc = 1
            for j in range(1, D):
                if drafts[j] == v_preds[j - 1]:
                    n_acc += 1
                else:
                    break

            stopped = False
            for tid in drafts[:n_acc]:
                if _append_tok(tid):
                    stopped = True
                    break
            if stopped:
                break

            m_idx = n_acc - 1
            h_next = hv_tail[:, m_idx : m_idx + 1, :]
            drafts = [v_preds[m_idx]] + [
                int(mx.argmax((head(h_next) @ e_eff.T)[0, 0]).item()) for head in model.mtp_heads
            ]
    else:
        while len(gen_bytes) < max_new_bytes:
            ctx = ids[-model.cfg.seq_len :]
            x = mx.array(ctx, dtype=mx.int32)[None, :]
            h, _ = model.forward_hidden(x, e_eff=e_eff)
            logits = (h[:, -1, :] @ e_eff.T)[0]
            passes += 1
            nxt = _sample_logits(logits, temperature, top_p)
            if _append_tok(nxt):
                break

    text = bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace")
    return text, {
        "bytes_generated": float(len(gen_bytes[:max_new_bytes])),
        "tokens_emitted": float(toks_emitted),
        "passes": float(passes),
        "bytes_per_pass": round(len(gen_bytes[:max_new_bytes]) / max(1, passes), 2),
    }


class MorphCharV4TinyModel(nn.Module):
    def __init__(self, cfg: MorphCharTinyConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Full-Rank Compositional CharHead-8k (id_rank=128 + char_hidden=128 = 256, 1.16M)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.030
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.045
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        share = max(1, int(cfg.kv_share_every))
        self.layers = [
            QKNormGatedSharedGQABlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ffn,
                is_shared_kv=(share > 1 and (idx % share != 0)),
                use_qk_norm=cfg.use_qk_norm,
                rope_theta=cfg.rope_theta,
            )
            for idx in range(cfg.n_layers)
        ]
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

    def forward_hidden(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]
        kv_bank: Optional[Tuple[mx.array, mx.array]] = None
        for layer in self.layers:
            if not layer.is_shared_kv:
                x, kv_bank = layer(x)
            else:
                x, kv_bank = layer(x, shared_kv=kv_bank)
        return self.core_norm(x), e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(token_ids, e_eff=e_eff, zero_char=zero_char, zero_eid=zero_eid)
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(token_ids, zero_char=zero_char, zero_eid=zero_eid)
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
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - char_head - mtp
        return {"total": total, "char_head": char_head, "core": core, "mtp": mtp}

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


class DenseB0MuonRef(nn.Module):
    """Exact Base-Fair-20M (19.03M, 16k BPE, 8L SwiGLU GQA, K=1 Soft-MTP) for honest Muon control."""

    def __init__(self, cfg: DenseB0RefConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.tok_emb.weight = mx.random.normal((cfg.vocab_size, cfg.d_model)) * 0.02
        self.layers = [
            StandardGQABlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.d_ffn, cfg.rope_theta)
            for _ in range(cfg.n_layers)
        ]
        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]

    def compute_effective_embeddings(self) -> mx.array:
        return self.tok_emb.weight

    def forward_hidden(self, token_ids: mx.array, e_eff: Optional[mx.array] = None) -> Tuple[mx.array, mx.array]:
        w = self.tok_emb.weight if e_eff is None else e_eff
        x = w[token_ids]
        for layer in self.layers:
            x = layer(x)
        return self.core_norm(x), w

    def __call__(self, token_ids: mx.array, e_eff: Optional[mx.array] = None) -> mx.array:
        h, w = self.forward_hidden(token_ids, e_eff=e_eff)
        return h @ w.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        zero_char: bool = False,
        zero_eid: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, w = self.forward_hidden(token_ids)
        targets = token_ids[:, 1:]
        ntp_logits = h[:, :-1, :] @ w.T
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
                    ce_k = nn.losses.cross_entropy(h_k @ w.T, token_ids[:, shift:], reduction="mean").astype(mx.float32)
                    total_loss = total_loss + per_head_w * ce_k
        return total_loss, exact_bpb, n_bytes

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        emb = self.tok_emb.weight.size
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        core = total - emb - mtp
        return {"total": total, "embedding": emb, "core": core, "mtp": mtp}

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
            self, self.tok_emb.weight, prompt, tokenizer, max_new_bytes, temperature, top_p, stop_char, use_speculative
        )
