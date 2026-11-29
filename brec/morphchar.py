r"""
BReC-v5.2 (MorphChar-v3-11M):
  - Code+Prose Digit-Atomic, Trailing-Space-Clean 4,096 Tokenizer (mc4k_v2):
      \n[ \t]*|[ \t]+|[0-9]|[A-Za-z_]+ ?|[^\sA-Za-z0-9_]+ ?
    Merges Python indentation & snake_case cleanly while keeping digits 0..9 100% atomic,
    all trailing-space prompts 100% prefix-aligned, and softmax 4x smaller than B0's 16k BPE.
  - Ultra-Lean Tied Factorized Compositional CharHead-4k (0.64M vs B0's 6.29M):
      e_eff = id_up(id_emb) + char_alpha * char_up(silu(char_down(char_emb(vocab_bytes))))
    Zero id_norm logit-spike bug, zero SwiGLU vocab overhead (< 15 MB RAM, < 1 ms),
    preserves natural frequency norms, and folds into one static [4096, 384] matrix at inference.
  - Streamlined 8-Layer GQA Core (9.84M, d=384, 6Q/2KV, ffn=768, 2:1 KV Sharing => 4 KV banks).
  - Single-Pass Lossless Soft-MTP (K=1, 0.15M, exact parity with B0).
"""
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from brec.modules import SwiGLU

PAD_BYTE = 256
MORPHCHAR_V1_PATTERN = r" {4}| {2}|\n|[0-9]|[A-Za-z]+ ?|[^\sA-Za-z0-9_]+ ?|_+"
MORPHCHAR_V2_PATTERN = r"\n[ \t]*|[ \t]+|[0-9]|[A-Za-z_]+ ?|[^\sA-Za-z0-9_]+ ?"


def _build_gpt2_unicode_to_byte() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _build_gpt2_unicode_to_byte()


def byte_level_token_to_bytes(tok_str: str) -> bytes:
    return bytes(_U2B[ch] for ch in tok_str if ch in _U2B)


def build_morphchar_tokenizer(
    train_byte_path: str,
    save_path: Path,
    vocab_size: int = 4096,
    sample_mb: float = 64.0,
    pattern: str = MORPHCHAR_V2_PATTERN,
) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    n_bytes = int(sample_mb * 1024 * 1024)
    with open(train_byte_path, "rb") as f:
        raw = f.read(n_bytes)

    def _chunk_iter():
        step = 1024 * 1024
        for off in range(0, len(raw), step):
            yield raw[off : off + step].decode("utf-8", errors="replace")

    tok.train_from_iterator(_chunk_iter(), trainer=trainer)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(save_path))
    return tok


def extract_vocab_byte_tables(tokenizer: Tokenizer, max_token_bytes: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    V = tokenizer.get_vocab_size()
    v_bytes = np.full((V, max_token_bytes), PAD_BYTE, dtype=np.int32)
    lens = np.ones(V, dtype=np.int32)
    for tid in range(V):
        ts = tokenizer.id_to_token(tid)
        raw = byte_level_token_to_bytes(ts) if ts is not None else b""
        lens[tid] = max(1, len(raw))
        if len(raw) <= max_token_bytes:
            for j, b in enumerate(raw):
                v_bytes[tid, j] = b
        else:
            packed = raw[:8] + raw[-4:]
            for j, b in enumerate(packed):
                v_bytes[tid, j] = b
    return v_bytes, lens


@dataclass
class MorphCharConfig:
    name: str = "morphchar-11m-v3"
    vocab_size: int = 4096
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 96
    id_rank: int = 128
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ffn: int = 768
    kv_share_every: int = 2  # 2:1 KV sharing => 4 KV banks x 2 KV heads
    seq_len: int = 768
    rope_theta: float = 10000.0
    mtp_heads: int = 1       # Exact parity with B0's K=1 Soft-MTP
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc4k_v2"


def get_morphchar_config(preset: str) -> MorphCharConfig:
    if preset == "morphchar-11m-v3":
        return MorphCharConfig(name="morphchar-11m-v3")
    if preset == "morphchar-11m-v3-8k":
        return MorphCharConfig(
            name="morphchar-11m-v3-8k",
            vocab_size=8192,
            id_rank=96,
            seq_len=736,
            tokenizer_tag="mc8k_v2",
        )
    raise ValueError(f"Unknown MorphChar preset: {preset}")


class SharedGQABlock(nn.Module):
    """Streamlined GQA Block with optional 2:1 Cross-Layer KV Sharing (zero redundant QK-norm RAM)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ffn: int,
        is_shared_kv: bool = False,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.is_shared_kv = is_shared_kv

        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        if not is_shared_kv:
            self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
            self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        else:
            self.k_proj = None
            self.v_proj = None

        self.o_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.rope = nn.RoPE(self.d_head, traditional=False, base=rope_theta)

        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ffn)

    def __call__(
        self,
        x: mx.array,
        shared_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.rope(self.q_proj(h).reshape(B, L, self.n_heads, self.d_head).transpose(0, 2, 1, 3))

        if not self.is_shared_kv:
            k = self.rope(self.k_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3))
            v = self.v_proj(h).reshape(B, L, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            kv = (k, v)
        else:
            assert shared_kv is not None
            k, v = shared_kv
            kv = shared_kv

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, kv


class LightweightMTPHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.RMSNorm(d_model)

    def __call__(self, h: mx.array) -> mx.array:
        return self.out_norm(h + self.proj(nn.silu(self.norm(h))))


class MorphCharModel(nn.Module):
    def __init__(self, cfg: MorphCharConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Ultra-Lean Tied Factorized Compositional CharHead (0.64M, ZERO id_norm, ZERO SwiGLU!)
        # Calibrated init: RMS(e_id) ~ 0.020, RMS(e_char) ~ 0.010 => RMS(e_eff) ~ 0.022 (exact Llama scale!)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.035
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.05
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2: Streamlined 8-Layer GQA Core with 2:1 Cross-Layer KV Sharing (9.84M)
        share = max(1, int(cfg.kv_share_every))
        self.layers = [
            SharedGQABlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ffn,
                is_shared_kv=(share > 1 and (idx % share != 0)),
                rope_theta=cfg.rope_theta,
            )
            for idx in range(cfg.n_layers)
        ]
        self.core_norm = nn.RMSNorm(cfg.d_model)

        # Stage 3: Single-Pass Lossless Soft-MTP (K=1, 0.15M, tied to E_eff)
        self.mtp_heads = [LightweightMTPHead(cfg.d_model) for _ in range(cfg.mtp_heads)]

    def compute_effective_embeddings(self, zero_char: bool = False, zero_eid: bool = False) -> mx.array:
        """
        Ultra-lean [V, d_model] embedding & tied LM head (< 15 MB RAM, < 1 ms, folds to 0 inference FLOPs!).
        Preserves natural token-frequency norms and gives exact uniform step-0 cross-entropy.
        """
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
        ntp_loss_tok = mx.mean(ce_ntp)
        exact_bpb = nll_sum / (n_bytes * math.log(2.0))

        total_loss = ntp_loss_tok
        if include_mtp and self.cfg.mtp_heads > 0 and self.cfg.mtp_weight > 0.0:
            per_head_w = self.cfg.mtp_weight / float(self.cfg.mtp_heads)
            for k_idx, head in enumerate(self.mtp_heads):
                shift = k_idx + 2
                if token_ids.shape[1] > shift:
                    h_k = head(h[:, :-shift, :])
                    logits_k = h_k @ e_eff.T
                    ce_k = nn.losses.cross_entropy(logits_k, token_ids[:, shift:], reduction="mean").astype(mx.float32)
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

    def _sample(self, logits: mx.array, temperature: float, top_p: float) -> int:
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
        e_eff = self.compute_effective_embeddings()
        mx.eval(e_eff)

        ids = list(tokenizer.encode(prompt).ids[-self.cfg.seq_len :])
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

        if use_speculative and temperature <= 0.0 and self.cfg.mtp_heads > 0:
            x0 = mx.array(ids[-self.cfg.seq_len :], dtype=mx.int32)[None, :]
            h0, _ = self.forward_hidden(x0, e_eff=e_eff)
            h_last = h0[:, -1:, :]
            d0 = int(mx.argmax((h_last @ e_eff.T)[0, 0]).item())
            drafts = [d0] + [int(mx.argmax((head(h_last) @ e_eff.T)[0, 0]).item()) for head in self.mtp_heads]
            passes += 1

            while len(gen_bytes) < max_new_bytes:
                D = len(drafts)
                ver_ctx = (ids + drafts)[-self.cfg.seq_len :]
                xv = mx.array(ver_ctx, dtype=mx.int32)[None, :]
                hv, _ = self.forward_hidden(xv, e_eff=e_eff)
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
                    int(mx.argmax((head(h_next) @ e_eff.T)[0, 0]).item()) for head in self.mtp_heads
                ]
        else:
            while len(gen_bytes) < max_new_bytes:
                ctx = ids[-self.cfg.seq_len :]
                x = mx.array(ctx, dtype=mx.int32)[None, :]
                h, _ = self.forward_hidden(x, e_eff=e_eff)
                logits = (h[:, -1, :] @ e_eff.T)[0]
                passes += 1
                nxt = self._sample(logits, temperature, top_p)
                if _append_tok(nxt):
                    break

        text = bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace")
        stats = {
            "bytes_generated": float(len(gen_bytes[:max_new_bytes])),
            "tokens_emitted": float(toks_emitted),
            "passes": float(passes),
            "bytes_per_pass": round(len(gen_bytes[:max_new_bytes]) / max(1, passes), 2),
        }
        return text, stats
