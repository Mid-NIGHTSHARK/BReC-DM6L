from typing import Optional, Tuple
import mlx.core as mx
import mlx.nn as nn


def _neg_inf(dtype: mx.Dtype) -> mx.array:
    return mx.array(-1e4 if dtype == mx.float16 else -1e9, dtype=dtype)


class CausalDepthwiseConv1d(nn.Module):
    """Strictly causal depthwise Conv1d in MLX NLC layout (B, L, C)."""

    def __init__(self, dims: int, kernel_size: int = 8):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            in_channels=dims,
            out_channels=dims,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            groups=dims,
            bias=True,
        )

    @property
    def weight(self) -> mx.array:
        return self.conv.weight

    @weight.setter
    def weight(self, val: mx.array):
        self.conv.weight = val

    def __call__(self, x: mx.array) -> mx.array:
        if self.kernel_size > 1:
            x = mx.pad(x, [(0, 0), (self.kernel_size - 1, 0), (0, 0)])
        return self.conv(x)


class SwiGLU(nn.Module):
    def __init__(self, dims: int, hidden_dims: int):
        super().__init__()
        self.w_gate = nn.Linear(dims, hidden_dims, bias=False)
        self.w_up = nn.Linear(dims, hidden_dims, bias=False)
        self.w_down = nn.Linear(hidden_dims, dims, bias=False)

    @property
    def weight(self) -> mx.array:
        return self.conv.weight

    @weight.setter
    def weight(self, val: mx.array):
        self.conv.weight = val

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class BlockChunkedSWA(nn.Module):
    """
    Strictly O(L * W) exact causal Sliding-Window Attention in pure native MLX.
    Splits Q into blocks of size W and attends to [prev_block, curr_block] (size 2W)
    in a single batched Metal SDPA call—zero LxL matrix ever materialized.
    """

    def __init__(
        self,
        dims: int,
        n_heads: int,
        n_kv_heads: int,
        window_size: int = 128,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert dims % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.dims = dims
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dims // n_heads
        self.window_size = window_size
        self.rope_base = rope_base
        self.scale = self.head_dim ** -0.5

        self.w_q = nn.Linear(dims, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(dims, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(dims, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, dims, bias=False)

    @property
    def weight(self) -> mx.array:
        return self.conv.weight

    @weight.setter
    def weight(self, val: mx.array):
        self.conv.weight = val

    def __call__(self, x: mx.array) -> mx.array:
        B, L, _ = x.shape
        W = self.window_size
        pad = (W - (L % W)) % W
        if pad > 0:
            x_in = mx.pad(x, [(0, 0), (0, pad), (0, 0)])
        else:
            x_in = x
        L_pad = x_in.shape[1]
        n_blk = L_pad // W

        q = self.w_q(x_in).reshape(B, L_pad, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.w_k(x_in).reshape(B, L_pad, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.w_v(x_in).reshape(B, L_pad, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)

        # Reshape into blocks: [B, H, n_blk, W, D]
        q_blk = q.reshape(B, self.n_heads, n_blk, W, self.head_dim)
        k_blk = k.reshape(B, self.n_kv_heads, n_blk, W, self.head_dim)
        v_blk = v.reshape(B, self.n_kv_heads, n_blk, W, self.head_dim)

        zeros_kv = mx.zeros((B, self.n_kv_heads, 1, W, self.head_dim), dtype=k.dtype)
        k_prev = mx.concatenate([zeros_kv, k_blk[:, :, :-1, :, :]], axis=2)
        v_prev = mx.concatenate([zeros_kv, v_blk[:, :, :-1, :, :]], axis=2)

        # Windowed KV of size 2W: [B, H_kv, n_blk, 2W, D]
        k_win = mx.concatenate([k_prev, k_blk], axis=3)
        v_win = mx.concatenate([v_prev, v_blk], axis=3)

        # Move n_blk next to B so SDPA runs in one batched call: [B * n_blk, H, W, D]
        q_b = q_blk.transpose(0, 2, 1, 3, 4).reshape(B * n_blk, self.n_heads, W, self.head_dim)
        k_b = k_win.transpose(0, 2, 1, 3, 4).reshape(B * n_blk, self.n_kv_heads, 2 * W, self.head_dim)
        v_b = v_win.transpose(0, 2, 1, 3, 4).reshape(B * n_blk, self.n_kv_heads, 2 * W, self.head_dim)

        # Exact causal sliding-window mask of width W
        q_pos = mx.arange(W)[:, None]          # [W, 1]
        k_pos = mx.arange(2 * W)[None, :]      # [1, 2W]
        # Block b > 0: attend iff q_pos < k_pos <= W + q_pos (exact width W)
        mask_other = (k_pos > q_pos) & (k_pos <= (W + q_pos))
        # Block b == 0: forbid zero-padded prefix (k_pos < W)
        mask_first = (k_pos >= W) & (k_pos <= (W + q_pos))

        blk_ids = mx.arange(n_blk)[:, None, None]  # [n_blk, 1, 1]
        allowed = mx.where(blk_ids == 0, mask_first[None, :, :], mask_other[None, :, :])  # [n_blk, W, 2W]
        allowed = mx.broadcast_to(allowed[None, :, None, :, :], (B, n_blk, 1, W, 2 * W))
        allowed = allowed.reshape(B * n_blk, 1, W, 2 * W)

        attn_mask = mx.where(allowed, mx.array(0.0, dtype=q.dtype), _neg_inf(q.dtype))
        out = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale, mask=attn_mask)

        # [B, n_blk, H, W, D] -> [B, L_pad, dims]
        out = out.reshape(B, n_blk, self.n_heads, W, self.head_dim)
        out = out.transpose(0, 1, 3, 2, 4).reshape(B, L_pad, self.dims)
        if pad > 0:
            out = out[:, :L, :]
        return self.w_o(out)


class ByteLayer(nn.Module):
    """Lightweight O(L) byte-level encoder/decoder block (Causal Conv1D + SWA + SwiGLU)."""

    def __init__(
        self,
        dims: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dims: int,
        window_size: int = 128,
        conv_kernel: int = 8,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.conv_norm = nn.RMSNorm(dims)
        self.conv = CausalDepthwiseConv1d(dims, kernel_size=conv_kernel)
        self.attn_norm = nn.RMSNorm(dims)
        self.attn = BlockChunkedSWA(dims, n_heads, n_kv_heads, window_size, rope_base)
        self.ffn_norm = nn.RMSNorm(dims)
        self.ffn = SwiGLU(dims, ffn_dims)

    @property
    def weight(self) -> mx.array:
        return self.conv.weight

    @weight.setter
    def weight(self, val: mx.array):
        self.conv.weight = val

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.conv(self.conv_norm(x))
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class StepLoRA(nn.Module):
    """Step-conditioned rank-r LoRA adapter for loop specialization (zero-init B)."""

    def __init__(self, dims: int, rank: int, max_steps: int):
        super().__init__()
        self.max_steps = max_steps
        self.A = mx.random.normal((max_steps, dims, rank)) * (dims ** -0.5)
        self.B = mx.zeros((max_steps, rank, dims))

    def __call__(self, x: mx.array, step_idx: int) -> mx.array:
        idx = min(step_idx, self.max_steps - 1)
        return (x @ self.A[idx]) @ self.B[idx]


class CoreAttention(nn.Module):
    """GQA Attention with RoPE and BeNice! KV-override hook."""

    def __init__(self, dims: int, n_heads: int, n_kv_heads: int, rope_base: float = 10000.0):
        super().__init__()
        assert dims % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.dims = dims
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dims // n_heads
        self.rope_base = rope_base
        self.scale = self.head_dim ** -0.5

        self.w_q = nn.Linear(dims, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(dims, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(dims, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, dims, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        kv_override: Optional[Tuple[mx.array, mx.array]] = None,
        return_kv: bool = False,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        B, M, _ = x.shape
        q = self.w_q(x).reshape(B, M, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)

        if kv_override is not None:
            k, v = kv_override
        else:
            k = self.w_k(x).reshape(B, M, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.w_v(x).reshape(B, M, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_base, scale=1.0, offset=0)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, M, self.dims)
        out = self.w_o(out)
        return (out, (k, v)) if return_kv else (out, None)


class CoreTransformerBlock(nn.Module):
    """Core chunk-level Transformer block with optional step-conditioned LoRA."""

    def __init__(
        self,
        dims: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dims: int,
        rope_base: float = 10000.0,
        lora_rank: int = 0,
        max_lora_steps: int = 0,
    ):
        super().__init__()
        self.attn_norm = nn.RMSNorm(dims)
        self.attn = CoreAttention(dims, n_heads, n_kv_heads, rope_base)
        self.ffn_norm = nn.RMSNorm(dims)
        self.ffn = SwiGLU(dims, ffn_dims)
        self.use_lora = lora_rank > 0 and max_lora_steps > 0
        if self.use_lora:
            self.step_lora = StepLoRA(dims, lora_rank, max_lora_steps)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        step_idx: int = 0,
        kv_override: Optional[Tuple[mx.array, mx.array]] = None,
        return_kv: bool = False,
    ) -> Tuple[mx.array, Optional[Tuple[mx.array, mx.array]]]:
        h_norm = self.attn_norm(x)
        attn_out, kv = self.attn(h_norm, mask=mask, kv_override=kv_override, return_kv=return_kv)
        x = x + attn_out

        f_norm = self.ffn_norm(x)
        ffn_out = self.ffn(f_norm)
        if self.use_lora:
            ffn_out = ffn_out + self.step_lora(f_norm, step_idx)
        x = x + ffn_out
        return x, kv
