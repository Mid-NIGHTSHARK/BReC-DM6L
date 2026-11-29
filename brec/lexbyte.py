"""
BReC-v4 (LexByte-13M):
  Dual-Path Morphological Patching + Weight-Tied 4k Atomic Morpheme Head + <SPELL> Byte Fallback.
  - Zero L=2048 neural byte layers, zero BPE merge tree, zero digit-merging corruption.
  - Weight-tied 4,096-entry Atomic Morpheme Head (1.57M, 4x smaller than 16k BPE, 24x smaller softmax).
  - Compositional CharPack Encoder (0.66M) keeps every rare/novel word 100% lossless entering Layer 1.
  - Unstarved 8-Layer Compact GQA Core (10.23M).
  - Ultra-lean <SPELL> Fallback Micro-Decoder (0.79M, d_loc=128) with exact chain-rule byte BPB.
"""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.patchbyte import (
    PAD_BYTE,
    CoreGQABlock,
    MicroPatchDecoderBlock,
    is_patch_end,
    pack_bytes_to_patches,
)
from brec.modules import SwiGLU


@dataclass
class LexByteConfig:
    name: str = "lexbyte-13m"
    vocab_shortlist: int = 4096  # 0..4094 = atomic head patches, 4095 = <SPELL>
    p_max: int = 8
    d_char: int = 64
    d_core: int = 384
    n_core_layers: int = 8
    core_heads: int = 6
    core_kv_heads: int = 2
    core_ffn: int = 768
    d_loc: int = 128
    n_dec_layers: int = 2
    dec_heads: int = 4
    dec_ffn: int = 256
    seq_patches: int = 448
    rope_theta: float = 10000.0
    kv_share_every: int = 1
    split_digits: bool = True
    code_delims: bool = True
    aux_head_spell_weight: float = 0.15

    @property
    def spell_id(self) -> int:
        return self.vocab_shortlist - 1


class PatchShortlist:
    """Deterministic mapping between morphological byte-patches (1..8 bytes) and IDs [0..V-2], plus <SPELL>=V-1."""

    def __init__(self, id_to_bytes: List[bytes], vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.spell_id = vocab_size - 1
        self.id_to_bytes: List[bytes] = id_to_bytes[: self.spell_id]
        self.bytes_to_id: Dict[bytes, int] = {b: i for i, b in enumerate(self.id_to_bytes)}
        self.id_to_row: List[List[int]] = [
            list(b) + [PAD_BYTE] * (8 - len(b)) for b in self.id_to_bytes
        ]

    def lookup(self, patch_bytes: bytes) -> int:
        return self.bytes_to_id.get(patch_bytes, self.spell_id)

    def map_patches_array(self, patches_np: np.ndarray) -> np.ndarray:
        """Map [..., P_max] uint16 padded patch array -> [...] int32 shortlist IDs."""
        orig_shape = patches_np.shape[:-1]
        flat = patches_np.reshape(-1, patches_np.shape[-1])
        out = np.empty(len(flat), dtype=np.int32)
        b2i = self.bytes_to_id
        sp = self.spell_id
        for idx, row in enumerate(flat.tolist()):
            # Strip trailing PAD_BYTEs cleanly
            end = len(row)
            while end > 0 and row[end - 1] >= PAD_BYTE:
                end -= 1
            out[idx] = b2i.get(bytes(row[:end]), sp)
        return out.reshape(orig_shape)

    def save(self, path: Path) -> None:
        payload = {
            "vocab_size": self.vocab_size,
            "patches_hex": [b.hex() for b in self.id_to_bytes],
        }
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path) -> "PatchShortlist":
        payload = json.loads(path.read_text())
        id_to_bytes = [bytes.fromhex(h) for h in payload["patches_hex"]]
        return cls(id_to_bytes, vocab_size=int(payload["vocab_size"]))

    @classmethod
    def build_from_train_bytes(
        cls,
        train_path: str,
        vocab_size: int = 4096,
        sample_mb: float = 64.0,
        p_max: int = 8,
        split_digits: bool = True,
        code_delims: bool = True,
    ) -> "PatchShortlist":
        """Build frequency-ordered shortlist strictly from train.bin (zero val/test leakage)."""
        n_bytes = int(sample_mb * 1024 * 1024)
        with open(train_path, "rb") as f:
            raw = f.read(n_bytes)

        patches, _, _, _, _ = pack_bytes_to_patches(
            raw,
            max_patches=None,
            p_max=p_max,
            include_tail=False,
            split_digits=split_digits,
            code_delims=code_delims,
        )
        counts: Counter = Counter()
        for row in patches.tolist():
            end = len(row)
            while end > 0 and row[end - 1] >= PAD_BYTE:
                end -= 1
            counts[bytes(row[:end])] += 1

        # Guarantee all single ASCII digits 0..9 and '\n' are always atomic head entries
        must_have = [bytes([d]) for d in range(48, 58)] + [b"\n"]
        top_k = vocab_size - 1
        ordered = [b for b, _ in counts.most_common(top_k)]
        present = set(ordered)
        for m in must_have:
            if m not in present:
                if len(ordered) >= top_k:
                    ordered.pop()
                ordered.append(m)
                present.add(m)
        return cls(ordered[:top_k], vocab_size=vocab_size)


def _last_real_byte_of_row(row: List[int]) -> int:
    for b in reversed(row):
        if b < PAD_BYTE:
            return int(b)
    return 10


class LexByteModel(nn.Module):
    def __init__(self, cfg: LexByteConfig):
        super().__init__()
        self.cfg = cfg
        self.p_max = cfg.p_max
        self.spell_id = cfg.spell_id

        # Stage 1: Compositional CharPack Encoder (all patches) + Weight-Tied Atomic Head Embedding
        self.patch_byte_emb = nn.Embedding(257, cfg.d_char)
        self.enc_proj = nn.Linear(cfg.p_max * cfg.d_char, cfg.d_core, bias=False)
        self.enc_norm1 = nn.RMSNorm(cfg.d_core)
        self.enc_mlp = SwiGLU(cfg.d_core, cfg.d_core)
        self.head_emb = nn.Embedding(cfg.vocab_shortlist, cfg.d_core)
        self.head_emb.weight = mx.random.normal((cfg.vocab_shortlist, cfg.d_core)) * 0.02
        self.lex_scale = mx.array(math.sqrt(float(cfg.d_core)), dtype=mx.float32)
        self.enc_norm2 = nn.RMSNorm(cfg.d_core)
        self.bos_core = mx.zeros((1, 1, cfg.d_core))

        # Stage 2: Unstarved 8-Layer Compact GQA Core
        self.core_layers = [
            CoreGQABlock(cfg.d_core, cfg.core_heads, cfg.core_kv_heads, cfg.core_ffn, cfg.rope_theta)
            for _ in range(cfg.n_core_layers)
        ]
        self.core_norm = nn.RMSNorm(cfg.d_core)

        # Stage 3: Ultra-Lean <SPELL> Fallback Micro-Decoder (d_loc=128, 0.79M)
        self.slot_proj = nn.Linear(cfg.d_core, cfg.p_max * cfg.d_loc, bias=False)
        self.dec_byte_emb = nn.Embedding(257, cfg.d_loc)
        self.dec_pos_emb = mx.random.normal((1, cfg.p_max, cfg.d_loc)) * 0.02
        self.dec_layers = [
            MicroPatchDecoderBlock(cfg.d_loc, cfg.dec_heads, cfg.dec_ffn)
            for _ in range(cfg.n_dec_layers)
        ]
        self.dec_norm = nn.RMSNorm(cfg.d_loc)
        self.byte_lm_head = nn.Linear(cfg.d_loc, 256, bias=False)

        p = cfg.p_max
        idx = mx.arange(p)
        mask_2d = mx.where(idx[:, None] >= idx[None, :], 0.0, -1e9)
        self._dec_mask = mask_2d[None, None, :, :]

    def encode_and_run_core(self, patches: mx.array, patch_ids: mx.array) -> mx.array:
        B, M, P = patches.shape
        x_char = self.enc_proj(self.patch_byte_emb(patches).reshape(B, M, P * self.cfg.d_char))
        x_char = x_char + self.enc_mlp(self.enc_norm1(x_char))
        x_lex = self.head_emb(patch_ids) * self.lex_scale.astype(x_char.dtype)
        x = self.enc_norm2(x_char + x_lex)

        kv_bank: Optional[Tuple[mx.array, mx.array]] = None
        share = max(1, int(self.cfg.kv_share_every))
        for idx, layer in enumerate(self.core_layers):
            use_shared = (share > 1) and (idx % share != 0)
            x, kv = layer(x, shared_kv=(kv_bank if use_shared else None))
            if not use_shared:
                kv_bank = kv
        return self.core_norm(x)

    def head_logits_from_cond(self, cond_core: mx.array) -> mx.array:
        """Weight-tied Atomic Morpheme Head logits: [B, M, 4096]."""
        return cond_core @ self.head_emb.weight.T

    def decode_spell_bytes(
        self,
        dec_cond: mx.array,
        target_patches: mx.array,
        prev_last_byte: mx.array,
    ) -> mx.array:
        """Strictly causal intra-patch byte logits [B, M, P_max, 256] for <SPELL> fallback."""
        B, M, P = target_patches.shape
        N = B * M
        plans = self.slot_proj(dec_cond).reshape(N, P, self.cfg.d_loc)
        prev_bytes = mx.concatenate(
            [prev_last_byte.reshape(N, 1), target_patches[:, :, :-1].reshape(N, P - 1)],
            axis=1,
        )
        u = self.dec_byte_emb(prev_bytes) + plans + self.dec_pos_emb[:, :P, :].astype(plans.dtype)
        cmask = self._dec_mask[:, :, :P, :P].astype(u.dtype)
        for layer in self.dec_layers:
            u = layer(u, cmask)
        return self.byte_lm_head(self.dec_norm(u)).reshape(B, M, P, 256)

    def _extract_prev_last_bytes(self, patches: mx.array) -> mx.array:
        B, M, _ = patches.shape
        valid_counts = mx.sum((patches < PAD_BYTE).astype(mx.int32), axis=-1)
        last_idx = mx.maximum(valid_counts - 1, 0)
        last_byte = mx.take_along_axis(patches, last_idx[:, :, None], axis=-1)[:, :, 0]
        bos_byte = mx.full((B, 1), 10, dtype=mx.int32)
        return mx.concatenate([bos_byte, last_byte[:, :-1]], axis=1)

    def __call__(
        self,
        patches: mx.array,
        patch_ids: mx.array,
        zero_core: bool = False,
        detach_head_dec: bool = False,
    ) -> Tuple[mx.array, mx.array]:
        B, M, _ = patches.shape
        prev_last = self._extract_prev_last_bytes(patches)
        if zero_core:
            cond_core = mx.zeros((B, M, self.cfg.d_core), dtype=self.bos_core.dtype)
        else:
            h_core = self.encode_and_run_core(patches, patch_ids)
            bos = mx.broadcast_to(self.bos_core.astype(h_core.dtype), (B, 1, self.cfg.d_core))
            cond_core = mx.concatenate([bos, h_core[:, :-1, :]], axis=1)

        head_logits = self.head_logits_from_cond(cond_core)
        if detach_head_dec:
            is_tail = (patch_ids == self.spell_id)[:, :, None]
            dec_cond = mx.where(is_tail, cond_core, mx.stop_gradient(cond_core))
        else:
            dec_cond = cond_core
        byte_logits = self.decode_spell_bytes(dec_cond, patches, prev_last)
        return head_logits, byte_logits

    def compute_loss(
        self,
        patches: mx.array,
        patch_ids: mx.array,
        skip_first_patch: bool = True,
        zero_core: bool = False,
        include_aux: bool = True,
    ) -> Dict[str, mx.array]:
        """
        100% exact, lossless chain-rule byte BPB:
          - Head patch (id < 4095): NLL = -log P_head(id)
          - Tail patch (id == 4095): NLL = -log P_head(<SPELL>) + sum_k -log P_micro(b_k | b_<k)
        """
        head_logits, byte_logits = self(
            patches, patch_ids, zero_core=zero_core, detach_head_dec=include_aux
        )
        if skip_first_patch:
            head_logits = head_logits[:, 1:, :]
            byte_logits = byte_logits[:, 1:, :, :]
            tgt_ids = patch_ids[:, 1:]
            tgt_bytes = patches[:, 1:, :]
        else:
            tgt_ids = patch_ids
            tgt_bytes = patches

        is_tail = (tgt_ids == self.spell_id).astype(mx.float32)  # [B, M']
        is_head = 1.0 - is_tail

        byte_mask = (tgt_bytes < PAD_BYTE).astype(mx.float32)  # [B, M', P]
        safe_bytes = mx.where(tgt_bytes < PAD_BYTE, tgt_bytes, 0)
        patch_byte_counts = mx.sum(byte_mask, axis=-1)  # [B, M']
        total_bytes = mx.maximum(mx.sum(patch_byte_counts), 1.0)

        ce_head = nn.losses.cross_entropy(head_logits, tgt_ids, reduction="none").astype(mx.float32)
        ce_bytes = nn.losses.cross_entropy(byte_logits, safe_bytes, reduction="none").astype(mx.float32) * byte_mask
        ce_patch_bytes = mx.sum(ce_bytes, axis=-1)  # [B, M']

        # Exact lossless arithmetic-coding NLL per patch
        exact_nll_sum = mx.sum(ce_head + is_tail * ce_patch_bytes)
        exact_loss = exact_nll_sum / total_bytes
        exact_bpb = exact_loss / math.log(2.0)

        # Diagnostic decomposition (sum of all 3 == exact_bpb!)
        head_nll_sum = mx.sum(is_head * ce_head)
        escape_nll_sum = mx.sum(is_tail * ce_head)
        tail_spell_nll_sum = mx.sum(is_tail * ce_patch_bytes)

        train_loss = exact_loss
        if include_aux and self.cfg.aux_head_spell_weight > 0.0:
            head_bytes = mx.maximum(mx.sum(is_head * patch_byte_counts), 1.0)
            aux_head_spell = mx.sum(is_head * ce_patch_bytes) / head_bytes
            train_loss = exact_loss + self.cfg.aux_head_spell_weight * aux_head_spell

        return {
            "loss": train_loss,
            "exact_bpb": exact_bpb,
            "n_bytes": total_bytes,
            "head_nll_sum": head_nll_sum,
            "escape_nll_sum": escape_nll_sum,
            "tail_spell_nll_sum": tail_spell_nll_sum,
            "tail_patch_frac": mx.mean(is_tail),
        }

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        head_tbl = self.head_emb.weight.size
        core = sum(v.size for _, v in tree_flatten(self.core_layers)) + sum(
            v.size for _, v in tree_flatten(self.core_norm.parameters())
        )
        dec = (
            sum(v.size for _, v in tree_flatten(self.slot_proj.parameters()))
            + sum(v.size for _, v in tree_flatten(self.dec_layers))
            + sum(v.size for _, v in tree_flatten(self.dec_byte_emb.parameters()))
            + self.dec_pos_emb.size
            + sum(v.size for _, v in tree_flatten(self.dec_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.byte_lm_head.parameters()))
        )
        enc = total - head_tbl - core - dec
        return {
            "total": total,
            "head_tied": head_tbl,
            "encoder": enc,
            "core": core,
            "micro_decoder": dec,
        }

    def _sample_from_logits(self, logits: mx.array, temperature: float, top_p: float) -> int:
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
        shortlist: PatchShortlist,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stop_char: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        """
        Native LexByte generation:
          - ~75-85% of patches emit ALL 4-8 bytes in ONE single Atomic Head step (zero micro-decoder calls!).
          - Only <SPELL> tail patches invoke the tiny 0.79M micro-decoder until is_patch_end() closes.
        """
        raw = prompt.encode("utf-8")
        comp, _, cur, prev_b, space_run = pack_bytes_to_patches(
            raw,
            p_max=self.p_max,
            include_tail=False,
            split_digits=self.cfg.split_digits,
            code_delims=self.cfg.code_delims,
        )
        comp_rows: List[List[int]] = comp.tolist()
        comp_ids: List[int] = shortlist.map_patches_array(comp).tolist() if len(comp) > 0 else []
        max_ctx = self.cfg.seq_patches

        def _get_cond_and_prev() -> Tuple[mx.array, int]:
            if not comp_rows:
                return self.bos_core, 10
            rows_ctx = comp_rows[-max_ctx:]
            ids_ctx = comp_ids[-max_ctx:]
            p_arr = mx.array(rows_ctx, dtype=mx.int32)[None, :, :]
            i_arr = mx.array(ids_ctx, dtype=mx.int32)[None, :]
            h = self.encode_and_run_core(p_arr, i_arr)
            return h[:, -1:, :], _last_real_byte_of_row(rows_ctx[-1])

        cond_core, patch_prev_byte = _get_cond_and_prev()
        mx.eval(cond_core)
        core_calls = 1
        atomic_hits = 0
        spell_calls = 0
        out_bytes: List[int] = []
        stop_ord = ord(stop_char) if stop_char else -1

        def _finish_spell_patch() -> bool:
            nonlocal cur, prev_b, space_run, cond_core, patch_prev_byte, core_calls
            pb_arr = mx.array([[patch_prev_byte]], dtype=mx.int32)
            while len(out_bytes) < max_new_bytes:
                slot = len(cur)
                padded = cur + [PAD_BYTE] * (self.p_max - slot)
                tgt = mx.array(padded, dtype=mx.int32)[None, None, :]
                b_logits = self.decode_spell_bytes(cond_core, tgt, pb_arr)[0, 0, slot, :]
                nxt = self._sample_from_logits(b_logits, temperature, top_p)
                if nxt == stop_ord:
                    return True
                out_bytes.append(nxt)
                cur.append(nxt)
                space_run = (space_run + 1) if nxt == 32 else 0
                end = is_patch_end(
                    prev_b,
                    nxt,
                    len(cur),
                    space_run,
                    self.p_max,
                    split_digits=self.cfg.split_digits,
                    code_delims=self.cfg.code_delims,
                )
                prev_b = nxt
                if end:
                    p_bytes = bytes(cur)
                    row = cur + [PAD_BYTE] * (self.p_max - len(cur))
                    comp_rows.append(row)
                    comp_ids.append(shortlist.lookup(p_bytes))
                    cur = []
                    space_run = 0
                    cond_core, patch_prev_byte = _get_cond_and_prev()
                    mx.eval(cond_core)
                    core_calls += 1
                    return False
            return True

        # If prompt ended mid-patch, complete the open patch via micro-decoder first
        if cur:
            spell_calls += 1
            if _finish_spell_patch():
                text = bytes(out_bytes).decode("utf-8", errors="replace")
                return text, {
                    "bytes_generated": float(len(out_bytes)),
                    "core_calls": float(core_calls),
                    "bytes_per_core_call": round(len(out_bytes) / max(1, core_calls), 2),
                    "atomic_head_frac": 0.0,
                }

        while len(out_bytes) < max_new_bytes:
            h_logits = self.head_logits_from_cond(cond_core)[0, 0, :]
            pid = self._sample_from_logits(h_logits, temperature, top_p)
            if pid < self.spell_id:
                atomic_hits += 1
                p_bytes = shortlist.id_to_bytes[pid]
                stopped = False
                for b in p_bytes:
                    if b == stop_ord:
                        stopped = True
                        break
                    out_bytes.append(b)
                    if len(out_bytes) >= max_new_bytes:
                        stopped = True
                        break
                if stopped:
                    break
                comp_rows.append(shortlist.id_to_row[pid])
                comp_ids.append(pid)
                prev_b = p_bytes[-1]
                space_run = 0
                cond_core, patch_prev_byte = _get_cond_and_prev()
                mx.eval(cond_core)
                core_calls += 1
            else:
                spell_calls += 1
                if _finish_spell_patch():
                    break

        total_patches = atomic_hits + spell_calls
        text = bytes(out_bytes).decode("utf-8", errors="replace")
        stats = {
            "bytes_generated": float(len(out_bytes)),
            "core_calls": float(core_calls),
            "bytes_per_core_call": round(len(out_bytes) / max(1, core_calls), 2),
            "atomic_head_frac": round(atomic_hits / max(1, total_patches), 3),
        }
        return text, stats
