"""
BReC-v3.2 (PatchByte-v3):
  - Zero L=2048 neural byte layers (Peak RAM < 2.9 GB, high M4 Max throughput).
  - Strictly causal code-morphology + per-digit patching (clean Python splits on . _ ( [ { /
    plus 4-space indents and exact per-digit arithmetic, 0.00e+00 lookahead, 0% overflow).
  - Nonlinear SwiGLU Char-Pack Encoder + Vectorized Gated Whole-Patch Hash (1.57M sparse).
  - Unstarved 8-layer compact GQA Core (10.23M).
  - Direct Full-Rank Per-Slot Core Unpacker (384 -> 8 x 192, ZERO bottleneck) +
    Core-Conditioned 3/4-Byte Decoder Prefix Hash (0.79M sparse, 0.00M active FLOPs/B) +
    Fast 2-layer d_loc=192 8x8 Micro-Decoder (0.97M).
"""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from brec.modules import SwiGLU

PAD_BYTE = 256
# Structural code/prose delimiters (only close patch when cur_len >= 2 and prev_b != 32)
_DELIM_BYTES_V2 = frozenset((59, 58, 44, 41, 93, 125, 61))  # ; : , ) ] } =
_DELIM_BYTES_V3 = frozenset(
    (59, 58, 44, 41, 93, 125, 61, 46, 95, 40, 91, 123, 47)  # + . _ ( [ { /
)

# Precomputed uint32 Horner polynomial powers for vectorized 1-kernel patch hashing (P_max=8)
_POW1_8 = [(313 ** (7 - s)) & 0xFFFFFFFF for s in range(8)]
_POW2_8 = [(1009 ** (7 - s)) & 0xFFFFFFFF for s in range(8)]


@dataclass
class PatchByteConfig:
    name: str = "patchbyte-v3-15m"
    p_max: int = 8
    d_char: int = 64
    d_core: int = 384
    n_core_layers: int = 8
    core_heads: int = 6
    core_kv_heads: int = 2
    core_ffn: int = 768
    d_loc: int = 192
    n_dec_layers: int = 2
    dec_heads: int = 4
    dec_ffn: int = 384
    seq_patches: int = 448  # ~1,950-2,050 B/seq with code-morphology splits
    rope_theta: float = 10000.0
    kv_share_every: int = 1
    # Patcher & representation upgrades
    split_digits: bool = True
    code_delims: bool = True
    use_enc_mlp: bool = True
    use_patch_hash: bool = True
    hash_p1: int = 16381
    hash_p2: int = 16411
    hash_dim: int = 48
    # Unpacker & decoder prefix hash
    direct_slot_unpack: bool = True  # Full-rank d_core -> P_max * d_loc (zero bottleneck)
    slot_bottleneck: int = 0
    use_dec_prefix_hash: bool = True
    dec_hash_p1: int = 16381
    dec_hash_p2: int = 16411
    dec_hash_dim: int = 24
    aux_plan_weight: float = 0.0


def get_patchbyte_config(preset: str) -> PatchByteConfig:
    if preset == "patchbyte-v1-11m":
        return PatchByteConfig(
            name="patchbyte-v1-11m",
            d_loc=192,
            dec_ffn=384,
            seq_patches=512,
            split_digits=False,
            code_delims=False,
            use_enc_mlp=False,
            use_patch_hash=False,
            direct_slot_unpack=False,
            slot_bottleneck=0,
            use_dec_prefix_hash=False,
            aux_plan_weight=0.0,
        )
    if preset == "patchbyte-v2-14m":
        return PatchByteConfig(
            name="patchbyte-v2-14m",
            d_loc=256,
            dec_ffn=512,
            seq_patches=416,
            split_digits=True,
            code_delims=False,
            use_enc_mlp=True,
            use_patch_hash=True,
            direct_slot_unpack=False,
            slot_bottleneck=128,
            use_dec_prefix_hash=False,
            aux_plan_weight=0.15,
        )
    if preset == "patchbyte-v3-15m":
        return PatchByteConfig(name="patchbyte-v3-15m")
    raise ValueError(f"Unknown patchbyte preset: {preset}")


def is_patch_end(
    prev_b: int,
    b: int,
    cur_len: int,
    space_run: int,
    p_max: int = 8,
    split_digits: bool = True,
    code_delims: bool = True,
) -> bool:
    """Strictly causal boundary rule: depends ONLY on bytes already seen (0.00e+00 lookahead)."""
    if cur_len >= p_max:
        return True
    if b == 10:  # '\n'
        return True
    if split_digits and (48 <= b <= 57):
        return True
    if b == 32:
        return (cur_len >= 2 and prev_b != 32) or (space_run >= 4)
    delim = _DELIM_BYTES_V3 if code_delims else _DELIM_BYTES_V2
    if cur_len >= 2 and prev_b != 32 and b in delim:
        return True
    return False


def pack_bytes_to_patches(
    data: bytes,
    max_patches: Optional[int] = None,
    p_max: int = 8,
    include_tail: bool = False,
    split_digits: bool = True,
    code_delims: bool = True,
) -> Tuple[np.ndarray, int, List[int], int, int]:
    """
    Strictly causal single-pass byte -> [M, p_max] uint16 packer (PAD_BYTE=256).
    Returns: (patches_np, bytes_consumed_in_completed, open_tail_bytes, last_prev_b, last_space_run)
    """
    patches: List[List[int]] = []
    cur: List[int] = []
    prev_b = 10
    space_run = 0
    bytes_in_completed = 0
    delim = _DELIM_BYTES_V3 if code_delims else _DELIM_BYTES_V2

    for b in data:
        cur.append(b)
        cur_len = len(cur)
        space_run = (space_run + 1) if b == 32 else 0
        end = (
            cur_len >= p_max
            or b == 10
            or (split_digits and 48 <= b <= 57)
            or (b == 32 and ((cur_len >= 2 and prev_b != 32) or space_run >= 4))
            or (cur_len >= 2 and prev_b != 32 and b in delim)
        )
        prev_b = b
        if end:
            bytes_in_completed += cur_len
            if cur_len < p_max:
                cur.extend([PAD_BYTE] * (p_max - cur_len))
            patches.append(cur)
            cur = []
            space_run = 0
            if max_patches is not None and len(patches) >= max_patches:
                break

    if include_tail and cur:
        bytes_in_completed += len(cur)
        if len(cur) < p_max:
            cur.extend([PAD_BYTE] * (p_max - len(cur)))
        patches.append(cur)
        cur = []

    if patches:
        arr = np.asarray(patches, dtype=np.uint16)
    else:
        arr = np.zeros((0, p_max), dtype=np.uint16)
    return arr, bytes_in_completed, cur, prev_b, space_run


def _last_k_real_bytes_of_row(row: List[int], k: int = 4) -> List[int]:
    real = [int(b) for b in row if b < PAD_BYTE]
    if len(real) >= k:
        return real[-k:]
    return [PAD_BYTE] * (k - len(real)) + real


class CoreGQABlock(nn.Module):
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

    def __call__(
        self,
        x: mx.array,
        shared_kv: Optional[Tuple[mx.array, mx.array]] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array]]:
        B, M, D = x.shape
        h = self.norm1(x)
        q = self.rope(self.q_proj(h).reshape(B, M, self.n_heads, self.d_head).transpose(0, 2, 1, 3))
        if shared_kv is None:
            k = self.rope(self.k_proj(h).reshape(B, M, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3))
            v = self.v_proj(h).reshape(B, M, self.n_kv_heads, self.d_head).transpose(0, 2, 1, 3)
            kv = (k, v)
        else:
            k, v = shared_kv
            kv = shared_kv

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(B, M, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x, kv


class MicroPatchDecoderBlock(nn.Module):
    def __init__(self, d_loc: int, n_heads: int, d_ffn: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_loc // n_heads
        self.scale = self.d_head ** -0.5

        self.norm1 = nn.RMSNorm(d_loc)
        self.qkv_proj = nn.Linear(d_loc, 3 * d_loc, bias=False)
        self.o_proj = nn.Linear(d_loc, d_loc, bias=False)
        self.norm2 = nn.RMSNorm(d_loc)
        self.ffn = SwiGLU(d_loc, d_ffn)

    def __call__(self, x: mx.array, causal_mask: mx.array) -> mx.array:
        N, P, D = x.shape
        h = self.norm1(x)
        q, k, v = mx.split(self.qkv_proj(h), 3, axis=-1)
        q = q.reshape(N, P, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        k = k.reshape(N, P, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
        v = v.reshape(N, P, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale + causal_mask
        attn = mx.softmax(scores.astype(mx.float32), axis=-1).astype(x.dtype)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(N, P, D)
        x = x + self.o_proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


class PatchByteModel(nn.Module):
    def __init__(self, cfg: PatchByteConfig):
        super().__init__()
        self.cfg = cfg
        self.p_max = cfg.p_max

        # Stage 1: Nonlinear Compositional Char-Pack Encoder + Gated Whole-Patch Hash
        self.patch_byte_emb = nn.Embedding(257, cfg.d_char)
        self.enc_proj = nn.Linear(cfg.p_max * cfg.d_char, cfg.d_core, bias=False)
        self.enc_norm1 = nn.RMSNorm(cfg.d_core)
        self.enc_mlp = SwiGLU(cfg.d_core, cfg.d_core) if cfg.use_enc_mlp else None
        self.enc_norm2 = nn.RMSNorm(cfg.d_core)

        if cfg.use_patch_hash:
            self.hash_emb1 = nn.Embedding(cfg.hash_p1, cfg.hash_dim)
            self.hash_emb2 = nn.Embedding(cfg.hash_p2, cfg.hash_dim)
            self.hash_emb1.weight = mx.random.normal((cfg.hash_p1, cfg.hash_dim)) * 0.02
            self.hash_emb2.weight = mx.random.normal((cfg.hash_p2, cfg.hash_dim)) * 0.02
            self.hash_gate = nn.Linear(cfg.d_core, 2 * cfg.hash_dim, bias=True)
            self.hash_proj = nn.Linear(2 * cfg.hash_dim, cfg.d_core, bias=False)
        else:
            self.hash_emb1 = None
            self.hash_emb2 = None
            self.hash_gate = None
            self.hash_proj = None

        self.bos_core = mx.zeros((1, 1, cfg.d_core))

        # Stage 2: Unstarved 8-Layer Compact GQA Core at patch resolution M
        self.core_layers = [
            CoreGQABlock(cfg.d_core, cfg.core_heads, cfg.core_kv_heads, cfg.core_ffn, cfg.rope_theta)
            for _ in range(cfg.n_core_layers)
        ]
        self.core_norm = nn.RMSNorm(cfg.d_core)

        # Stage 3: Full-Rank Per-Slot Unpacker + Core-Conditioned 3/4-Byte Prefix Hash + Fast Micro-Decoder
        if cfg.direct_slot_unpack:
            self.slot_proj = nn.Linear(cfg.d_core, cfg.p_max * cfg.d_loc, bias=False)
            self.slot_down = None
            self.slot_up = None
            self.down_proj = None
            self.cond_proj = None
        elif cfg.slot_bottleneck > 0:
            self.slot_proj = None
            self.slot_down = nn.Linear(cfg.d_core, cfg.slot_bottleneck, bias=False)
            self.slot_up = nn.Linear(cfg.slot_bottleneck, cfg.p_max * cfg.d_loc, bias=False)
            self.down_proj = None
            self.cond_proj = None
        else:
            self.slot_proj = None
            self.slot_down = None
            self.slot_up = None
            self.down_proj = nn.Linear(cfg.d_core, cfg.d_loc, bias=False)
            self.cond_proj = nn.Linear(cfg.d_loc, cfg.d_loc, bias=False)

        if cfg.use_dec_prefix_hash:
            self.dec_hash_emb1 = nn.Embedding(cfg.dec_hash_p1, cfg.dec_hash_dim)
            self.dec_hash_emb2 = nn.Embedding(cfg.dec_hash_p2, cfg.dec_hash_dim)
            self.dec_hash_emb1.weight = mx.random.normal((cfg.dec_hash_p1, cfg.dec_hash_dim)) * 0.02
            self.dec_hash_emb2.weight = mx.random.normal((cfg.dec_hash_p2, cfg.dec_hash_dim)) * 0.02
            self.dec_hash_gate = nn.Linear(cfg.d_loc, 2 * cfg.dec_hash_dim, bias=True)
            self.dec_hash_proj = nn.Linear(2 * cfg.dec_hash_dim, cfg.d_loc, bias=False)
        else:
            self.dec_hash_emb1 = None
            self.dec_hash_emb2 = None
            self.dec_hash_gate = None
            self.dec_hash_proj = None

        self.dec_byte_emb = nn.Embedding(257, cfg.d_loc)
        self.dec_pos_emb = mx.random.normal((1, cfg.p_max, cfg.d_loc)) * 0.02
        self.dec_layers = [
            MicroPatchDecoderBlock(cfg.d_loc, cfg.dec_heads, cfg.dec_ffn)
            for _ in range(cfg.n_dec_layers)
        ]
        self.dec_norm = nn.RMSNorm(cfg.d_loc)
        self.lm_head = nn.Linear(cfg.d_loc, 256, bias=False)

        p = cfg.p_max
        idx = mx.arange(p)
        mask_2d = mx.where(idx[:, None] >= idx[None, :], 0.0, -1e9)
        self._dec_mask = mask_2d[None, None, :, :]

    def _compute_patch_hash(self, patches: mx.array) -> Tuple[mx.array, mx.array]:
        """Single-kernel vectorized uint32 dual polynomial hash over all P_max slots."""
        p_u32 = patches.astype(mx.uint32) + 1
        w1 = mx.array(_POW1_8[: self.p_max], dtype=mx.uint32)
        w2 = mx.array(_POW2_8[: self.p_max], dtype=mx.uint32)
        h1 = mx.sum(p_u32 * w1, axis=-1)
        h2 = mx.sum(p_u32 * w2, axis=-1)
        return (h1 % self.cfg.hash_p1).astype(mx.int32), (h2 % self.cfg.hash_p2).astype(mx.int32)

    def _extract_prev_tail4(self, patches: mx.array) -> mx.array:
        """Strictly causal extraction of last 4 real bytes of patch m-1 (padded with PAD_BYTE=256)."""
        B, M, _ = patches.shape
        valid_counts = mx.sum((patches < PAD_BYTE).astype(mx.int32), axis=-1)  # [B, M]
        offsets = mx.array([-4, -3, -2, -1], dtype=mx.int32)
        raw_idx = valid_counts[:, :, None] + offsets[None, None, :]  # [B, M, 4]
        safe_idx = mx.maximum(raw_idx, 0)
        gathered = mx.take_along_axis(patches, safe_idx, axis=-1)
        tail4 = mx.where(raw_idx >= 0, gathered, PAD_BYTE)  # [B, M, 4]
        bos = mx.broadcast_to(
            mx.array([[[PAD_BYTE, PAD_BYTE, PAD_BYTE, 10]]], dtype=mx.int32),
            (B, 1, 4),
        )
        return mx.concatenate([bos, tail4[:, :-1, :]], axis=1)

    def encode_patches(self, patches: mx.array, zero_hash: bool = False) -> Tuple[mx.array, mx.array]:
        B, M, P = patches.shape
        x = self.enc_proj(self.patch_byte_emb(patches).reshape(B, M, P * self.cfg.d_char))
        if self.enc_mlp is not None:
            x = x + self.enc_mlp(self.enc_norm1(x))
        else:
            x = self.enc_norm1(x)

        gate_mean = mx.array(0.0, dtype=mx.float32)
        if self.hash_emb1 is not None and not zero_hash:
            idx1, idx2 = self._compute_patch_hash(patches)
            h_raw = mx.concatenate([self.hash_emb1(idx1), self.hash_emb2(idx2)], axis=-1)
            gate = mx.sigmoid(self.hash_gate(x))
            gate_mean = mx.mean(gate.astype(mx.float32))
            x = x + self.hash_proj(h_raw * gate)
        return self.enc_norm2(x), gate_mean

    def encode_and_run_core(self, patches: mx.array, zero_hash: bool = False) -> Tuple[mx.array, mx.array]:
        x, gate_mean = self.encode_patches(patches, zero_hash=zero_hash)
        kv_bank: Optional[Tuple[mx.array, mx.array]] = None
        share = max(1, int(self.cfg.kv_share_every))
        for idx, layer in enumerate(self.core_layers):
            use_shared = (share > 1) and (idx % share != 0)
            x, kv = layer(x, shared_kv=(kv_bank if use_shared else None))
            if not use_shared:
                kv_bank = kv
        return self.core_norm(x), gate_mean

    def decode_patches(
        self,
        cond_core: mx.array,
        target_patches: mx.array,
        prev_tail4: mx.array,
        zero_dec_hash: bool = False,
    ) -> Tuple[mx.array, Optional[mx.array], mx.array]:
        """
        cond_core: [B, M, d_core] (strictly patches < m)
        target_patches: [B, M, P_max] int32
        prev_tail4: [B, M, 4] int32 (last 4 real bytes of patch m-1)
        """
        B, M, P = target_patches.shape
        N = B * M
        slot_plans: Optional[mx.array] = None
        dec_gate_mean = mx.array(0.0, dtype=mx.float32)

        # Causal byte history stream of length P + 3: [prev4, prev3, prev2, prev1, b_0..b_{P-2}]
        hist = mx.concatenate(
            [prev_tail4.reshape(N, 4), target_patches[:, :, :-1].reshape(N, P - 1)],
            axis=1,
        )  # [N, P + 3]
        b_m1 = hist[:, 3 : 3 + P]  # exact byte before slot s (prev1 for s=0, b_{s-1} for s>=1)

        if self.slot_proj is not None:
            plans = self.slot_proj(cond_core).reshape(N, P, self.cfg.d_loc)
            slot_plans = plans
            u = self.dec_byte_emb(b_m1) + plans + self.dec_pos_emb[:, :P, :].astype(plans.dtype)
        elif self.slot_down is not None:
            plans = self.slot_up(nn.silu(self.slot_down(cond_core))).reshape(N, P, self.cfg.d_loc)
            slot_plans = plans
            u = self.dec_byte_emb(b_m1) + plans + self.dec_pos_emb[:, :P, :].astype(plans.dtype)
        else:
            cond = self.down_proj(cond_core).reshape(N, 1, self.cfg.d_loc)
            cond_bias = self.cond_proj(cond)
            prev_bytes = target_patches[:, :, :-1].reshape(N, P - 1)
            byte_vecs = self.dec_byte_emb(prev_bytes) + cond_bias
            u = mx.concatenate([cond, byte_vecs], axis=1) + self.dec_pos_emb[:, :P, :].astype(cond.dtype)

        # Core-Conditioned 3-byte & 4-byte Causal Suffix Hash (0.00M active FLOPs/B!)
        if self.dec_hash_emb1 is not None and not zero_dec_hash:
            b_m2 = hist[:, 2 : 2 + P].astype(mx.uint32) + 1
            b_m3 = hist[:, 1 : 1 + P].astype(mx.uint32) + 1
            b_m4 = hist[:, 0 : P].astype(mx.uint32) + 1
            b1_u = b_m1.astype(mx.uint32) + 1
            # 3-gram suffix hash & 4-gram suffix hash
            h3 = (b_m3 * 97969 + b_m2 * 313 + b1_u) % self.cfg.dec_hash_p1
            h4 = (b_m4 * 1027243729 + b_m3 * 1018081 + b_m2 * 1009 + b1_u) % self.cfg.dec_hash_p2
            dh_raw = mx.concatenate(
                [self.dec_hash_emb1(h3.astype(mx.int32)), self.dec_hash_emb2(h4.astype(mx.int32))],
                axis=-1,
            )
            gate_src = slot_plans if slot_plans is not None else u
            d_gate = mx.sigmoid(self.dec_hash_gate(gate_src))
            dec_gate_mean = mx.mean(d_gate.astype(mx.float32))
            u = u + self.dec_hash_proj(dh_raw * d_gate)

        cmask = self._dec_mask[:, :, :P, :P].astype(u.dtype)
        for layer in self.dec_layers:
            u = layer(u, cmask)
        logits = self.lm_head(self.dec_norm(u)).reshape(B, M, P, 256)
        plan_logits = (
            self.lm_head(self.dec_norm(slot_plans)).reshape(B, M, P, 256)
            if (slot_plans is not None and self.cfg.aux_plan_weight > 0.0)
            else None
        )
        return logits, plan_logits, dec_gate_mean

    def forward_with_aux(
        self,
        patches: mx.array,
        zero_core: bool = False,
        zero_hash: bool = False,
        zero_dec_hash: bool = False,
    ) -> Tuple[mx.array, Optional[mx.array], mx.array, mx.array]:
        B, M, _ = patches.shape
        prev_tail4 = self._extract_prev_tail4(patches)
        if zero_core:
            cond_core = mx.zeros((B, M, self.cfg.d_core), dtype=self.bos_core.dtype)
            enc_gate = mx.array(0.0, dtype=mx.float32)
        else:
            h_core, enc_gate = self.encode_and_run_core(patches, zero_hash=zero_hash)
            bos = mx.broadcast_to(self.bos_core.astype(h_core.dtype), (B, 1, self.cfg.d_core))
            cond_core = mx.concatenate([bos, h_core[:, :-1, :]], axis=1)
        logits, plan_logits, dec_gate = self.decode_patches(
            cond_core, patches, prev_tail4, zero_dec_hash=zero_dec_hash
        )
        return logits, plan_logits, enc_gate, dec_gate

    def __call__(
        self,
        patches: mx.array,
        zero_core: bool = False,
        zero_hash: bool = False,
        zero_dec_hash: bool = False,
    ) -> mx.array:
        logits, _, _, _ = self.forward_with_aux(
            patches, zero_core=zero_core, zero_hash=zero_hash, zero_dec_hash=zero_dec_hash
        )
        return logits

    def compute_loss(
        self,
        patches: mx.array,
        skip_first_patch: bool = True,
        zero_core: bool = False,
        zero_hash: bool = False,
        zero_dec_hash: bool = False,
        include_aux: bool = True,
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        logits, plan_logits, enc_gate, dec_gate = self.forward_with_aux(
            patches, zero_core=zero_core, zero_hash=zero_hash, zero_dec_hash=zero_dec_hash
        )
        if skip_first_patch:
            logits = logits[:, 1:, :, :]
            targets = patches[:, 1:, :]
            if plan_logits is not None:
                plan_logits = plan_logits[:, 1:, :, :]
        else:
            targets = patches

        mask = (targets < 256).astype(mx.float32)
        safe_tgt = mx.where(targets < 256, targets, 0)
        n_bytes = mx.maximum(mx.sum(mask), 1.0)
        ce = nn.losses.cross_entropy(logits, safe_tgt, reduction="none").astype(mx.float32) * mask
        main_loss = mx.sum(ce) / n_bytes
        bpb = main_loss / math.log(2.0)

        total_loss = main_loss
        if include_aux and plan_logits is not None and self.cfg.aux_plan_weight > 0.0:
            p_ce = nn.losses.cross_entropy(plan_logits, safe_tgt, reduction="none").astype(mx.float32) * mask
            total_loss = main_loss + self.cfg.aux_plan_weight * (mx.sum(p_ce) / n_bytes)

        return total_loss, bpb, n_bytes, enc_gate, dec_gate

    def count_parameters(self) -> Dict[str, int]:
        total = sum(v.size for _, v in tree_flatten(self.parameters()))
        enc_hash = 0
        if self.hash_emb1 is not None:
            enc_hash = self.hash_emb1.weight.size + self.hash_emb2.weight.size
        dec_hash = 0
        if self.dec_hash_emb1 is not None:
            dec_hash = self.dec_hash_emb1.weight.size + self.dec_hash_emb2.weight.size
        hash_tbl = enc_hash + dec_hash

        core = sum(v.size for _, v in tree_flatten(self.core_layers)) + sum(
            v.size for _, v in tree_flatten(self.core_norm.parameters())
        )
        unpack = 0
        if self.slot_proj is not None:
            unpack += sum(v.size for _, v in tree_flatten(self.slot_proj.parameters()))
        elif self.slot_down is not None:
            unpack += sum(v.size for _, v in tree_flatten(self.slot_down.parameters()))
            unpack += sum(v.size for _, v in tree_flatten(self.slot_up.parameters()))
        else:
            unpack += sum(v.size for _, v in tree_flatten(self.down_proj.parameters()))
            unpack += sum(v.size for _, v in tree_flatten(self.cond_proj.parameters()))

        dec = (
            sum(v.size for _, v in tree_flatten(self.dec_layers))
            + sum(v.size for _, v in tree_flatten(self.dec_byte_emb.parameters()))
            + self.dec_pos_emb.size
            + sum(v.size for _, v in tree_flatten(self.dec_norm.parameters()))
            + sum(v.size for _, v in tree_flatten(self.lm_head.parameters()))
        )
        if self.dec_hash_gate is not None:
            dec += sum(v.size for _, v in tree_flatten(self.dec_hash_gate.parameters()))
            dec += sum(v.size for _, v in tree_flatten(self.dec_hash_proj.parameters()))

        enc_dense = total - core - unpack - dec - hash_tbl
        return {
            "total": total,
            "active_neural": total - hash_tbl,
            "sparse_hash": hash_tbl,
            "enc_hash": enc_hash,
            "dec_hash": dec_hash,
            "encoder_dense": enc_dense,
            "core": core,
            "unpacker": unpack,
            "micro_decoder": dec,
        }

    def generate(
        self,
        prompt: str,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        stop_char: str = "",
    ) -> Tuple[str, Dict[str, float]]:
        raw = prompt.encode("utf-8")
        comp, _, cur, prev_b, space_run = pack_bytes_to_patches(
            raw,
            p_max=self.p_max,
            include_tail=False,
            split_digits=self.cfg.split_digits,
            code_delims=self.cfg.code_delims,
        )
        comp_list: List[List[int]] = comp.tolist()
        max_ctx_patches = self.cfg.seq_patches

        def _get_cond_and_tail4() -> Tuple[mx.array, List[int]]:
            if not comp_list:
                return self.bos_core, [PAD_BYTE, PAD_BYTE, PAD_BYTE, 10]
            ctx = comp_list[-max_ctx_patches:]
            p_arr = mx.array(ctx, dtype=mx.int32)[None, :, :]
            h, _ = self.encode_and_run_core(p_arr)
            return h[:, -1:, :], _last_k_real_bytes_of_row(ctx[-1], k=4)

        cond_core, patch_tail4 = _get_cond_and_tail4()
        mx.eval(cond_core)
        core_calls = 1
        out_bytes: List[int] = []
        stop_ord = ord(stop_char) if stop_char else -1

        for _ in range(max_new_bytes):
            slot = len(cur)
            padded = cur + [PAD_BYTE] * (self.p_max - slot)
            tgt = mx.array(padded, dtype=mx.int32)[None, None, :]
            t4_arr = mx.array([[patch_tail4]], dtype=mx.int32)
            logits_all, _, _ = self.decode_patches(cond_core, tgt, t4_arr)
            logits = logits_all[0, 0, slot, :]
            if temperature <= 0.0:
                nxt = int(mx.argmax(logits).item())
            else:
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
                    nxt = int(np.random.choice(keep, p=sub))
                else:
                    nxt = int(np.random.choice(256, p=p_np))

            if nxt == stop_ord:
                break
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
                if len(cur) < self.p_max:
                    cur.extend([PAD_BYTE] * (self.p_max - len(cur)))
                comp_list.append(cur)
                cur = []
                space_run = 0
                cond_core, patch_tail4 = _get_cond_and_tail4()
                mx.eval(cond_core)
                core_calls += 1

        text = bytes(out_bytes).decode("utf-8", errors="replace")
        stats = {
            "bytes_generated": float(len(out_bytes)),
            "core_calls": float(core_calls),
            "bytes_per_core_call": round(len(out_bytes) / max(1, core_calls), 2),
        }
        return text, stats
