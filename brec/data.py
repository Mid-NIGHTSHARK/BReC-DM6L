"""
Shared Byte-Identical Data Pipeline for BReC-v1 and Dense BPE Baselines.
Both architectures consume the EXACT same raw UTF-8 .bin shards on disk.
"""
from pathlib import Path
from typing import Iterator, Tuple
import numpy as np
import mlx.core as mx
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def train_bpe_tokenizer(
    byte_shard_path: str,
    save_path: str,
    vocab_size: int = 16384,
    max_train_bytes: int = 50_000_000,
) -> Tokenizer:
    """Train a fast, fair, byte-level BPE tokenizer directly on our UTF-8 training shard."""
    raw = Path(byte_shard_path).read_bytes()[:max_train_bytes]
    text = raw.decode("utf-8", errors="replace")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    # Chunk into lines so Rust trainer parallelizes cleanly
    lines = text.splitlines(keepends=True)
    tokenizer.train_from_iterator(lines, trainer=trainer)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(save_path)
    return tokenizer


def encode_shard_to_tokens(
    byte_shard_path: str,
    tokenizer_path: str,
    out_tok_path: str,
    chunk_bytes: int = 4_000_000,
) -> Tuple[int, int, float]:
    """
    Encode a raw UTF-8 .bin shard into uint16 BPE tokens and return
    (total_bytes, total_tokens, exact_bytes_per_token).
    """
    tok = Tokenizer.from_file(tokenizer_path)
    raw = Path(byte_shard_path).read_bytes()
    total_bytes = len(raw)

    all_ids = []
    for start in range(0, total_bytes, chunk_bytes):
        piece = raw[start : start + chunk_bytes].decode("utf-8", errors="replace")
        enc = tok.encode(piece)
        all_ids.extend(enc.ids)

    arr = np.array(all_ids, dtype=np.uint16)
    Path(out_tok_path).parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_tok_path)
    total_tokens = int(arr.size)
    bpt = float(total_bytes) / max(1, total_tokens)
    return total_bytes, total_tokens, bpt


class ByteShardDataset:
    """Zero-copy memmap raw UTF-8 byte shard loader for BReC-v1."""

    def __init__(self, bin_path: str, seq_len: int, seed: int = 42):
        self.path = Path(bin_path)
        self.data = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.seq_len = seq_len
        self.n_bytes = int(self.data.size)
        assert self.n_bytes > seq_len + 1, f"Shard {bin_path} too small ({self.n_bytes} bytes)."
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> mx.array:
        max_start = self.n_bytes - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        batch = np.stack([self.data[s : s + self.seq_len] for s in starts], axis=0)
        return mx.array(batch.astype(np.int32))

    def iter_eval_batches(self, batch_size: int, max_batches: int = 32) -> Iterator[mx.array]:
        stride = self.seq_len
        max_chunks = (self.n_bytes - 1) // stride
        n_batches = min(max_batches, max_chunks // batch_size)
        for b in range(n_batches):
            seqs = []
            for i in range(batch_size):
                s = (b * batch_size + i) * stride
                seqs.append(self.data[s : s + self.seq_len])
            yield mx.array(np.stack(seqs, axis=0).astype(np.int32))


class TokenShardDataset:
    """Zero-copy memmap uint16 BPE token shard loader for Dense BPE baselines."""

    def __init__(self, tok_bin_path: str, seq_len: int, bytes_per_token: float, seed: int = 42):
        self.path = Path(tok_bin_path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.bytes_per_token = bytes_per_token
        self.n_tokens = int(self.data.size)
        assert self.n_tokens > seq_len + 1, f"Token shard {tok_bin_path} too small ({self.n_tokens} tokens)."
        self.rng = np.random.default_rng(seed)

    def sample_batch(self, batch_size: int) -> mx.array:
        max_start = self.n_tokens - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        batch = np.stack([self.data[s : s + self.seq_len] for s in starts], axis=0)
        return mx.array(batch.astype(np.int32))

    def iter_eval_batches(self, batch_size: int, max_batches: int = 32) -> Iterator[mx.array]:
        stride = self.seq_len
        max_chunks = (self.n_tokens - 1) // stride
        n_batches = min(max_batches, max_chunks // batch_size)
        for b in range(n_batches):
            seqs = []
            for i in range(batch_size):
                s = (b * batch_size + i) * stride
                seqs.append(self.data[s : s + self.seq_len])
            yield mx.array(np.stack(seqs, axis=0).astype(np.int32))
