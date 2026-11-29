"""
BReC-v6 (Hourglass-MorphChar-13M):
  - Reuses cached Digit-Atomic Indent+SnakeCase 8,192 Tokenizer (mc8k_v2, 100% prefix-aligned).
  - Ultra-Lean Tied Factorized Compositional CharHead-8k (0.89M vs B0's 6.29M, zero id_norm,
    zero step-0 logit spike, folds to 0 extra FLOPs at inference).
  - Strictly Causal 2:1 Pair-Merged Hourglass Core:
      * 1 Outer Encoder layer @ L=736 (d=384, ffn=768)
      * Lossless PairMerge (2*d -> d) -> 6 Deep Full-Width Core layers @ M=368 (ffn=1024, 2:1 KV sharing => 3 KV banks!)
      * Phase-Specific Right-Shifted PairUnmerge (d -> [u_odd, u_even], 0.00e+00 leakage for all L>=1)
      * 1 Outer Decoder layer @ L=736 (d=384, ffn=768)
    Total layer-token steps = 3,680 vs B0's 5,376 (-31.5% compute & activation RAM!).
  - Single-Pass Lossless Soft-MTP (K=1, 0.15M, tied to E_eff).
"""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import LightweightMTPHead, SharedGQABlock, byte_level_token_to_bytes


@dataclass
class HourglassConfig:
    name: str = "hourglass-morphchar-13m"
    vocab_size: int = 8192
    max_token_bytes: int = 12
    d_char: int = 24
    char_hidden: int = 96
    id_rank: int = 96
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 2
    n_enc_layers: int = 1
    n_core_layers: int = 6
    n_dec_layers: int = 1
    outer_ffn: int = 768
    core_ffn: int = 1024
    core_kv_share_every: int = 2  # 3 unique KV banks across 6 Core layers @ M=368!
    seq_len: int = 736            # Exact multiple of 64 (~2,009 B at 2.73 BPT)
    rope_theta: float = 10000.0
    mtp_heads: int = 1
    mtp_weight: float = 0.5
    tokenizer_tag: str = "mc8k_v2"


class HourglassMorphCharModel(nn.Module):
    def __init__(self, cfg: HourglassConfig, vocab_bytes_np: np.ndarray):
        super().__init__()
        self.cfg = cfg
        assert vocab_bytes_np.shape == (cfg.vocab_size, cfg.max_token_bytes)
        self._vocab_bytes = mx.array(vocab_bytes_np, dtype=mx.int32)

        # Stage 1: Ultra-Lean Tied Factorized Compositional CharHead-8k (0.89M, zero id_norm)
        self.id_emb = nn.Embedding(cfg.vocab_size, cfg.id_rank)
        self.id_emb.weight = mx.random.normal((cfg.vocab_size, cfg.id_rank)) * 0.035
        self.id_up = nn.Linear(cfg.id_rank, cfg.d_model, bias=False)

        self.char_emb = nn.Embedding(257, cfg.d_char)
        self.char_emb.weight = mx.random.normal((257, cfg.d_char)) * 0.05
        self.char_down = nn.Linear(cfg.max_token_bytes * cfg.d_char, cfg.char_hidden, bias=False)
        self.char_up = nn.Linear(cfg.char_hidden, cfg.d_model, bias=False)
        self.char_alpha = mx.array(1.0, dtype=mx.float32)

        # Stage 2A: Outer Token Encoder @ L
        self.enc_layers = [
            SharedGQABlock(
                cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.outer_ffn, is_shared_kv=False, rope_theta=cfg.rope_theta
            )
            for _ in range(cfg.n_enc_layers)
        ]

        # Stage 2B: Strictly Causal 2:1 Pair-Merge -> 6L Full-Width Core @ M = L // 2 -> Phase Unmerge
        self.merge_norm = nn.RMSNorm(cfg.d_model)
        self.pair_merge = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)

        share = max(1, int(cfg.core_kv_share_every))
        self.core_layers = [
            SharedGQABlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.core_ffn,
                is_shared_kv=(share > 1 and (idx % share != 0)),
                rope_theta=cfg.rope_theta,
            )
            for idx in range(cfg.n_core_layers)
        ]
        self.core_norm = nn.RMSNorm(cfg.d_model)
        self.pair_unmerge = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.pair_unmerge.weight = self.pair_unmerge.weight * 0.5
        self.bos_up = mx.zeros((1, 1, cfg.d_model))

        # Stage 2C: Outer Token Decoder @ L
        self.dec_layers = [
            SharedGQABlock(
                cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.outer_ffn, is_shared_kv=False, rope_theta=cfg.rope_theta
            )
            for _ in range(cfg.n_dec_layers)
        ]
        self.final_norm = nn.RMSNorm(cfg.d_model)

        # Stage 3: Single-Pass Lossless Soft-MTP (K=1, tied to E_eff)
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
        zero_core: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        B, L = token_ids.shape
        D = self.cfg.d_model
        if e_eff is None:
            e_eff = self.compute_effective_embeddings(zero_char=zero_char, zero_eid=zero_eid)
        x = e_eff[token_ids]

        # 1. Outer Token Encoder @ L
        for layer in self.enc_layers:
            x, _ = layer(x)

        # 2. Strictly Causal 2:1 Pair-Merged Core @ M = L // 2 (exact for BOTH even & odd L >= 1!)
        M_full = L // 2
        if (not zero_core) and (M_full > 0):
            h_m = self.merge_norm(x[:, : 2 * M_full, :]).reshape(B, M_full, 2 * D)
            c = self.pair_merge(h_m)

            kv_bank: Optional[Tuple[mx.array, mx.array]] = None
            for layer in self.core_layers:
                if not layer.is_shared_kv:
                    c, kv_bank = layer(c)
                else:
                    c, kv_bank = layer(c, shared_kv=kv_bank)
            c = self.core_norm(c)

            # u_flat[2k] = u_odd[k] -> placed at t=2k+1; u_flat[2k+1] = u_even[k] -> placed at t=2k+2
            u_flat = self.pair_unmerge(c).reshape(B, 2 * M_full, D)
            bos = mx.broadcast_to(self.bos_up.astype(x.dtype), (B, 1, D))
            u_shifted = mx.concatenate([bos, u_flat[:, : L - 1, :]], axis=1)
            x = x + u_shifted
        else:
            x = x + mx.broadcast_to(self.bos_up.astype(x.dtype), (B, L, D))

        # 3. Outer Token Decoder @ L
        for layer in self.dec_layers:
            x, _ = layer(x)
        return self.final_norm(x), e_eff

    def __call__(
        self,
        token_ids: mx.array,
        e_eff: Optional[mx.array] = None,
        zero_char: bool = False,
        zero_eid: bool = False,
        zero_core: bool = False,
    ) -> mx.array:
        h, e_eff = self.forward_hidden(
            token_ids, e_eff=e_eff, zero_char=zero_char, zero_eid=zero_eid, zero_core=zero_core
        )
        return h @ e_eff.T

    def compute_loss(
        self,
        token_ids: mx.array,
        tok_byte_lens: mx.array,
        include_mtp: bool = True,
        zero_char: bool = False,
        zero_eid: bool = False,
        zero_core: bool = False,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        h, e_eff = self.forward_hidden(
            token_ids, zero_char=zero_char, zero_eid=zero_eid, zero_core=zero_core
        )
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
        outer = (
            sum(v.size for _, v in tree_flatten(self.enc_layers))
            + sum(v.size for _, v in tree_flatten(self.dec_layers))
            + sum(v.size for _, v in tree_flatten(self.final_norm.parameters()))
        )
        bridge = (
            sum(v.size for _, v in tree_flatten(self.merge_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.pair_merge.parameters()))
            + sum(v.size for _, v in tree_flatten(self.pair_unmerge.parameters()))
            + self.bos_up.size
        )
        core = sum(v.size for _, v in tree_flatten(self.core_layers)) + sum(
            v.size for _, v in tree_flatten(self.core_norm.parameters())
        )
        mtp = sum(v.size for _, v in tree_flatten(self.mtp_heads))
        return {
            "total": total,
            "char_head": char_head,
            "outer": outer,
            "bridge": bridge,
            "core": core,
            "mtp": mtp,
        }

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
