"""
Stage 0 M4 Max Hardware Profiler & Zero-Attention Byte Shell Micro-Benchmarks (FP32, B=8):
  1. Exact RAM & Speed Attribution: isolates B0's 16k Softmax RAM vs R4c's 3 SWA ByteLayers RAM.
  2. Strict Zero-Attention O(L) Byte Shell Micro-Benchmarks (L=2048, d_byte=192, 1+2 layers):
       - MultiScaleConvGLU (dilations 1, 4, 16 => 145-byte receptive field, zero self-attention)
       - ParallelRGLRU (Griffin/Hawk selective gated recurrence via full parallel scan)
       - BlockScanRGLRU (exact 2-level hierarchical scan, block=32 => >2x fewer saved tensors)
  3. Full End-to-End V3-0 Candidate (~10.8M params, Zero-Attn Shell + 8L d=384 Core, max_chunks=640)
     vs B0 (19.18M) and R4c (19.03M) real M4 Max Peak RAM & Throughput!
"""
import math
import time
from typing import Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from brec import BReCModel, get_config
from brec.baselines import DenseBPEModel, get_dense_config
from brec.chunking import DynamicChunker, SmoothDechunker, parallel_ema_scan
from brec.loss import hnet_ratio_loss, soft_mtp_loss
from brec.model import MultiByteHead
from brec.modules import SwiGLU
from brec.recurrent import ParcaeRecurrentCore
from brec.train import _optimizer_state_handles, build_compiled_brec_step, build_compiled_dense_step, make_optimizer


def parallel_ema_scan_with_a(u: mx.array, a: mx.array, axis: int = 1) -> Tuple[mx.array, mx.array]:
    """Exact parallel associative scan returning both cumulative state u and cumulative decay a."""
    orig_dtype = u.dtype
    u = u.astype(mx.float32)
    a = a.astype(mx.float32)
    if axis != 1:
        u = mx.swapaxes(u, 1, axis)
        a = mx.swapaxes(a, 1, axis)
    M = u.shape[1]
    step = 1
    while step < M:
        u_right = a[:, step:, :] * u[:, :-step, :] + u[:, step:, :]
        a_right = a[:, step:, :] * a[:, :-step, :]
        u = mx.concatenate([u[:, :step, :], u_right], axis=1)
        a = mx.concatenate([a[:, :step, :], a_right], axis=1)
        step *= 2
    if axis != 1:
        u = mx.swapaxes(u, 1, axis)
        a = mx.swapaxes(a, 1, axis)
    return u.astype(orig_dtype), a.astype(orig_dtype)


def block_ema_scan(u: mx.array, a: mx.array, block_size: int = 32) -> mx.array:
    """
    Exact 2-level hierarchical associative scan (block_size=32).
    Mathematically identical to full parallel_ema_scan (< 1e-6 error), with >2x fewer saved
    backprop tensors at L=2048 (5 local levels + tiny 64-block summary scan vs 11 full-L levels).
    """
    B, L, D = u.shape
    orig_dtype = u.dtype
    u_f = u.astype(mx.float32)
    a_f = a.astype(mx.float32)

    rem = L % block_size
    if rem != 0:
        pad_len = block_size - rem
        u_f = mx.concatenate([u_f, mx.zeros((B, pad_len, D), dtype=mx.float32)], axis=1)
        a_f = mx.concatenate([a_f, mx.ones((B, pad_len, D), dtype=mx.float32)], axis=1)
    L_pad = u_f.shape[1]
    n_blk = L_pad // block_size

    # Level 1: local scan inside each block of length C=32
    u_b = u_f.reshape(B * n_blk, block_size, D)
    a_b = a_f.reshape(B * n_blk, block_size, D)
    h_loc, a_pre = parallel_ema_scan_with_a(u_b, a_b, axis=1)
    h_loc = h_loc.reshape(B, n_blk, block_size, D)
    a_pre = a_pre.reshape(B, n_blk, block_size, D)

    # Level 2: scan across block summaries [B, n_blk, D]
    blk_u = h_loc[:, :, -1, :]
    blk_a = a_pre[:, :, -1, :]
    blk_h, _ = parallel_ema_scan_with_a(blk_u, blk_a, axis=1)

    carry = mx.concatenate([mx.zeros((B, 1, D), dtype=mx.float32), blk_h[:, :-1, :]], axis=1)
    h_global = (h_loc + a_pre * carry[:, :, None, :]).reshape(B, L_pad, D)
    return h_global[:, :L, :].astype(orig_dtype)


class CausalDilatedDepthwiseConv1d(nn.Module):
    """Portable, strictly causal dilated depthwise conv (works cleanly inside mx.compile)."""

    def __init__(self, dims: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.dims = dims
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size - 1) * dilation
        self.weight = mx.random.normal((kernel_size, dims)) * (1.0 / math.sqrt(float(kernel_size)))

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        x_pad = mx.concatenate([mx.zeros((B, self.pad, D), dtype=x.dtype), x], axis=1)
        out = mx.zeros_like(x)
        w = self.weight.astype(x.dtype)
        for k in range(self.kernel_size):
            start = self.pad - k * self.dilation
            out = out + x_pad[:, start : start + L, :] * w[k][None, None, :]
        return out


class MultiScaleConvGLULayer(nn.Module):
    """Zero-attention O(L) byte layer with 145-byte multi-scale receptive field (d=1, 4, 16) + SwiGLU."""

    def __init__(self, dims: int, ffn_dims: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(dims)
        self.in_proj = nn.Linear(dims, 2 * dims, bias=False)
        self.conv_d1 = CausalDilatedDepthwiseConv1d(dims, kernel_size=4, dilation=1)
        self.conv_d4 = CausalDilatedDepthwiseConv1d(dims, kernel_size=8, dilation=4)
        self.conv_d16 = CausalDilatedDepthwiseConv1d(dims, kernel_size=8, dilation=16)
        self.out_proj = nn.Linear(dims, dims, bias=False)
        self.norm2 = nn.RMSNorm(dims)
        self.ffn = SwiGLU(dims, ffn_dims)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        u, g = mx.split(self.in_proj(h), 2, axis=-1)
        mixed = self.conv_d1(u) + self.conv_d4(u) + self.conv_d16(u)
        x = x + self.out_proj(mixed * nn.silu(g))
        x = x + self.ffn(self.norm2(x))
        return x


class RGLRULayer(nn.Module):
    """
    Griffin/Hawk-style Selective Gated Linear Recurrence Byte Layer (Zero Self-Attention).
    Uses a short causal k=4 conv + input-gated selective exponential decay recurrence + SwiGLU.
    """

    def __init__(self, dims: int, ffn_dims: int, use_block_scan: bool = True, block_size: int = 32):
        super().__init__()
        self.dims = dims
        self.use_block_scan = use_block_scan
        self.block_size = block_size
        self.c_const = 8.0

        self.norm1 = nn.RMSNorm(dims)
        self.in_proj = nn.Linear(dims, 2 * dims, bias=False)
        self.short_conv = CausalDilatedDepthwiseConv1d(dims, kernel_size=4, dilation=1)
        self.gate_proj = nn.Linear(dims, 2 * dims, bias=True)
        self.a_param = mx.full((dims,), -2.0)  # softplus(-2) ~ 0.127 => gentle initial memory decay
        self.out_proj = nn.Linear(dims, dims, bias=False)

        self.norm2 = nn.RMSNorm(dims)
        self.ffn = SwiGLU(dims, ffn_dims)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm1(x)
        u_raw, branch_gate = mx.split(self.in_proj(h), 2, axis=-1)
        u_conv = self.short_conv(u_raw)
        r_logit, i_logit = mx.split(self.gate_proj(u_conv), 2, axis=-1)

        r_gate = mx.sigmoid(r_logit.astype(mx.float32))
        i_gate = mx.sigmoid(i_logit.astype(mx.float32))
        a = mx.exp(-self.c_const * nn.softplus(self.a_param.astype(mx.float32))[None, None, :] * r_gate)
        # Preserve unit variance of the recurrent state across decay scales
        scale_u = mx.sqrt(mx.maximum(1.0 - a * a, 1e-6))
        u_in = (scale_u * i_gate * u_conv.astype(mx.float32)).astype(x.dtype)

        if self.use_block_scan:
            rec = block_ema_scan(u_in, a.astype(x.dtype), block_size=self.block_size)
        else:
            rec = parallel_ema_scan(u_in, a.astype(x.dtype))

        x = x + self.out_proj(rec * nn.silu(branch_gate))
        x = x + self.ffn(self.norm2(x))
        return x


class PrototypeV3Model(nn.Module):
    """End-to-End V3-0 Speed/RAM Prototype (~10.8M params): Zero-Attn Byte Shell + 8L d=384 Core."""

    def __init__(self, shell_type: str = "block_rglru", d_byte: int = 192, d_core: int = 384, n_core: int = 8):
        super().__init__()
        self.d_byte = d_byte
        self.target_chunk_size = 4.5
        self.byte_emb = nn.Embedding(256, d_byte)
        ffn_b = int(d_byte * 2.5)

        def _make_shell():
            if shell_type == "conv_glu":
                return MultiScaleConvGLULayer(d_byte, ffn_b)
            if shell_type == "par_rglru":
                return RGLRULayer(d_byte, ffn_b, use_block_scan=False)
            return RGLRULayer(d_byte, ffn_b, use_block_scan=True, block_size=32)

        self.byte_encoder = [_make_shell()]
        self.chunker = DynamicChunker(d_byte, target_chunk_size=4.5, max_chunks=640)
        self.up_proj = nn.Linear(d_byte, d_core, bias=False)

        core_cfg = get_config("hbyte-20m")
        core_cfg.d_core = d_core
        core_cfg.core_heads = 6
        core_cfg.core_kv_heads = 2
        core_cfg.core_ffn = 1024
        core_cfg.n_core_layers = n_core
        core_cfg.n_prelude = 0
        core_cfg.n_coda = 0
        core_cfg.use_parcae_arloop = False
        core_cfg.default_eval_depth = 1
        self.core = ParcaeRecurrentCore(core_cfg)

        self.down_proj = nn.Linear(d_core, d_byte, bias=False)
        self.dechunker = SmoothDechunker(d_byte, skip_weight=0.4)
        self.byte_decoder = [_make_shell(), _make_shell()]
        self.final_norm = nn.RMSNorm(d_byte)
        self.mtp_heads = [MultiByteHead(d_byte) for _ in range(3)]

    def compute_loss(self, byte_ids: mx.array):
        z = self.byte_emb(byte_ids)
        for layer in self.byte_encoder:
            z = layer(z)
        chunks, chunk_aux = self.chunker(z)
        c_out, _ = self.core(self.up_proj(chunks), chunk_mask=chunk_aux["chunk_mask"], num_loops=1, training=True)
        h = self.dechunker(self.down_proj(c_out), z, chunk_aux)
        for layer in self.byte_decoder:
            h = layer(h)
        ntp_h = self.final_norm(h)
        mtp_hs = [head(h) for head in self.mtp_heads]
        lm_loss, _ = soft_mtp_loss(ntp_h[:, :-1, :], [x[:, :-1, :] for x in mtp_hs], self.byte_emb.weight, byte_ids[:, 1:], mtp_weight=0.5, is_soft=True)
        r_loss = hnet_ratio_loss(chunk_aux["p_all"], chunk_aux["b_all"], self.target_chunk_size)
        return lm_loss + 0.02 * r_loss

    def total_params(self) -> int:
        return sum(v.size for _, v in tree_flatten(self.parameters()))


def _bench_brec_cfg(label: str, cfg, batch: mx.array, steps: int = 5):
    mx.clear_cache()
    mx.reset_peak_memory()
    m = BReCModel(cfg)
    mx.eval(m.parameters())
    opt = make_optimizer("brec", peak_lr=8e-4, weight_decay=0.1, hash_lr_mult=3.0)
    handles = _optimizer_state_handles(opt, "brec")
    step_fn = build_compiled_brec_step(m, opt, num_loops=1, is_soft_mtp=True, grad_clip=1.0, use_compile=True, use_prior=False)
    pw = mx.array(0.0, dtype=mx.float32)

    out = step_fn(batch, pw)
    mx.eval(m.state, *handles, mx.random.state, *out)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = step_fn(batch, pw)
        mx.eval(m.state, *handles, mx.random.state, *out)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * batch.size) / dt
    params = m.count_parameters()["total"] / 1e6
    print(f"  {label:46s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def _bench_dense_cfg(label: str, preset: str, seq_len: int, mtp_heads: int, bpt: float, steps: int = 5):
    mx.clear_cache()
    mx.reset_peak_memory()
    cfg = get_dense_config(preset)
    cfg.seq_len = seq_len
    cfg.mtp_heads = mtp_heads
    m = DenseBPEModel(cfg)
    mx.eval(m.parameters())
    opt = make_optimizer("dense", peak_lr=8e-4, weight_decay=0.1)
    handles = _optimizer_state_handles(opt, "dense")
    step_fn = build_compiled_dense_step(m, opt, bytes_per_token=bpt, grad_clip=1.0, use_compile=True, is_soft_mtp=(mtp_heads > 0))
    batch = mx.random.randint(0, cfg.vocab_size, (8, seq_len), dtype=mx.int32)

    out = step_fn(batch)
    mx.eval(m.state, *handles, *out)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = step_fn(batch)
        mx.eval(m.state, *handles, *out)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * 8 * seq_len * bpt) / dt
    params = m.count_parameters()["total"] / 1e6
    print(f"  {label:46s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def _bench_v3_proto(label: str, shell_type: str, batch: mx.array, steps: int = 5):
    mx.clear_cache()
    mx.reset_peak_memory()
    m = PrototypeV3Model(shell_type=shell_type, d_byte=192, d_core=384, n_core=8)
    mx.eval(m.parameters())
    opt = optim.AdamW(learning_rate=8e-4, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(model, x):
        return model.compute_loss(x)

    vg = nn.value_and_grad(m, loss_fn)
    state = [m.state, opt.state]

    def step_fn(x):
        loss, grads = vg(m, x)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        opt.update(m, grads)
        return loss

    c_step = mx.compile(step_fn, inputs=state, outputs=state)
    l0 = c_step(batch)
    mx.eval(m.state, opt.state, l0)
    t0 = time.perf_counter()
    for _ in range(steps):
        l0 = c_step(batch)
        mx.eval(m.state, opt.state, l0)
    dt = time.perf_counter() - t0
    ram = mx.get_peak_memory() / (1024 ** 3)
    bps = (steps * batch.size) / dt
    params = m.total_params() / 1e6
    print(f"  {label:46s} | {params:5.2f}M | {ram:5.2f} GB | {bps:9,.0f} B/s")


def main():
    mx.random.seed(42)
    byte_batch = mx.random.randint(32, 122, (8, 2048), dtype=mx.int32)

    print("====================================================================================")
    print("1. M4 MAX EXACT TRAINING RAM & SPEED ATTRIBUTION (FP32, B=8, COMPILED FWD+BWD+OPT)")
    print("====================================================================================")
    print(f"  {'Configuration':46s} | {'Params':>6s} | {'Peak RAM':>8s} | {'Throughput':>13s}")
    print("  " + "-" * 83)

    _bench_dense_cfg("B0: Base-Fair-20M (L=672, V=16k, SoftMTP K=3)", "base-fair-20m", 672, 3, 3.0546)
    _bench_dense_cfg("B0: Base-Fair-20M (No SoftMTP, K=0 => 16k cost)", "base-fair-20m", 672, 0, 3.0546)

    cfg_r4c = get_config("bytehash-v2c-20m")
    _bench_brec_cfg("R4c: Full (1+2 SWA Byte + 3.54M Hash + 4L)", cfg_r4c, byte_batch)

    cfg_no_mem = get_config("bytehash-v2c-20m")
    cfg_no_mem.byte_memory_type = "none"
    _bench_brec_cfg("R4c: No ByteHash (1+2 SWA Byte + 4L Core)", cfg_no_mem, byte_batch)

    cfg_no_byte = get_config("bytehash-v2c-20m")
    cfg_no_byte.byte_memory_type = "none"
    cfg_no_byte.n_byte_enc = 0
    cfg_no_byte.n_byte_dec = 0
    _bench_brec_cfg("R4c: No ByteLayers & No Hash (4L Core Only)", cfg_no_byte, byte_batch)

    print("\n====================================================================================")
    print("2. FULL END-TO-END V3-0 ZERO-ATTENTION PROTOTYPES (~10.8M, d_byte=192, 8L d=384 Core)")
    print("====================================================================================")
    print(f"  {'Prototype (B=8, L=2048, max_chunks=640)':46s} | {'Params':>6s} | {'Peak RAM':>8s} | {'Throughput':>13s}")
    print("  " + "-" * 83)
    _bench_v3_proto("V3-0A: MultiScaleConvGLU (d=1,4,16) + 8L Core", "conv_glu", byte_batch)
    _bench_v3_proto("V3-0B: ParallelRGLRU (full 11-lvl) + 8L Core", "par_rglru", byte_batch)
    _bench_v3_proto("V3-0C: BlockScanRGLRU (2-lvl C=32) + 8L Core", "block_rglru", byte_batch)


if __name__ == "__main__":
    main()
