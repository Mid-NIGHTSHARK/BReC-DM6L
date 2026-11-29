from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class BReCConfig:
    name: str = "brec-20m"
    vocab_size: int = 256
    seq_len: int = 2048

    # Stage 1: Narrow Local O(L * W) Byte Encoder / Decoder
    d_byte: int = 256
    byte_heads: int = 4
    byte_kv_heads: int = 2
    byte_ffn: int = 768
    n_byte_enc: int = 1
    n_byte_dec: int = 1
    swa_window: int = 32
    conv_kernel: int = 8
    skip_weight: float = 0.5

    # Stage 1.5: Optional O(1) Conditional Byte Memory (Milestones 5A, 5B, 6A, 6B)
    byte_memory_type: str = "none"  # "none" | "tngram" | "hash"
    byte_memory_order: int = 6
    byte_memory_rank: int = 768
    byte_hash_heads: int = 2
    byte_hash_buckets: int = 4093
    byte_hash_buckets_by_order: Optional[Tuple[int, ...]] = None  # Order-scaled primes for n=2..order
    byte_hash_dim: int = 32
    byte_memory_dual_gate: bool = False
    byte_memory_core_cond_dec: bool = False
    byte_memory_dropout: float = 0.0

    # Stage 2: Word-End Prior-Guided Dynamic Chunker + Power-of-2 Fixed-Bucket Packer
    target_chunk_size: float = 4.5
    max_chunks: int = 512

    # Stage 3: Chunk-Level Transformer Core (Single-Pass or Contractive Recurrent)
    d_core: int = 768
    core_heads: int = 12
    core_kv_heads: int = 3
    core_ffn: int = 2560
    adapter_ffn: int = 1024
    n_prelude: int = 1
    n_core_layers: int = 2
    n_coda: int = 1
    linear_adapters: bool = False
    max_lora_steps: int = 8
    lora_rank: int = 8
    arloop_window: int = 3
    parcae_dt_logit: float = -1.5
    train_depths: Tuple[int, ...] = (2, 3, 4)
    default_eval_depth: int = 4
    k_backprop: int = 4
    use_parcae_arloop: bool = True

    # Stage 4: Chunk-Aligned Multi-Byte Soft-MTP
    mtp_heads: int = 3  # K=3 extra heads => predicts 4 bytes total (t+1..t+4)
    mtp_weight: float = 0.5
    ratio_loss_weight: float = 0.05

    # System & Scaling Controls
    rope_base: float = 10000.0
    use_checkpoint: bool = True
    enable_v2_memory_hook: bool = False


def get_config(preset: str) -> BReCConfig:
    """
    Presets: tiny, hbyte-20m, bytegram-20m, bytehash-20m,
             bytehash-v2-20m (R4), bytehash-v2-sg-20m (R5), bytehash-v2b-20m (R4b),
             bytehash-v2c-20m (R4c Flagship), 20m, 38m, 85m, 2b, 4b.
    """
    preset = preset.lower()
    if preset == "tiny":
        return BReCConfig(
            name="brec-tiny",
            seq_len=256,
            d_byte=64,
            byte_heads=2,
            byte_kv_heads=1,
            byte_ffn=192,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.5,
            target_chunk_size=5.5,
            max_chunks=96,
            d_core=256,
            core_heads=4,
            core_kv_heads=2,
            core_ffn=688,
            adapter_ffn=384,
            n_prelude=1,
            n_core_layers=2,
            n_coda=1,
            linear_adapters=False,
            lora_rank=4,
            parcae_dt_logit=-1.5,
            train_depths=(2, 3, 4),
            k_backprop=4,
            ratio_loss_weight=0.05,
            use_checkpoint=False,
        )
    if preset == "hbyte-20m":
        return BReCConfig(
            name="hbyte-20m",
            seq_len=2048,
            d_byte=256,
            byte_heads=4,
            byte_kv_heads=2,
            byte_ffn=768,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.4,
            byte_memory_type="none",
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=512,
            core_heads=8,
            core_kv_heads=2,
            core_ffn=1408,
            n_prelude=0,
            n_core_layers=6,
            n_coda=0,
            linear_adapters=True,
            lora_rank=0,
            train_depths=(1,),
            default_eval_depth=1,
            k_backprop=1,
            use_parcae_arloop=False,
            ratio_loss_weight=0.02,
            use_checkpoint=False,
        )
    if preset == "bytegram-20m":
        return BReCConfig(
            name="bytegram-20m",
            seq_len=2048,
            d_byte=256,
            byte_heads=4,
            byte_kv_heads=2,
            byte_ffn=768,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.4,
            byte_memory_type="tngram",
            byte_memory_order=6,
            byte_memory_rank=768,
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=512,
            core_heads=8,
            core_kv_heads=2,
            core_ffn=1216,
            n_prelude=0,
            n_core_layers=6,
            n_coda=0,
            linear_adapters=True,
            lora_rank=0,
            train_depths=(1,),
            default_eval_depth=1,
            k_backprop=1,
            use_parcae_arloop=False,
            ratio_loss_weight=0.02,
            use_checkpoint=False,
        )
    if preset == "bytehash-20m":
        return BReCConfig(
            name="bytehash-20m",
            seq_len=2048,
            d_byte=256,
            byte_heads=4,
            byte_kv_heads=2,
            byte_ffn=768,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.4,
            byte_memory_type="hash",
            byte_memory_order=6,
            byte_hash_heads=2,
            byte_hash_buckets=4093,
            byte_hash_dim=32,
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=512,
            core_heads=8,
            core_kv_heads=2,
            core_ffn=1216,
            n_prelude=0,
            n_core_layers=6,
            n_coda=0,
            linear_adapters=True,
            lora_rank=0,
            train_depths=(1,),
            default_eval_depth=1,
            k_backprop=1,
            use_parcae_arloop=False,
            ratio_loss_weight=0.02,
            use_checkpoint=False,
        )
    if preset == "bytehash-v2-20m":
        return BReCConfig(
            name="bytehash-v2-20m",
            seq_len=2048,
            d_byte=256,
            byte_heads=4,
            byte_kv_heads=2,
            byte_ffn=768,
            n_byte_enc=1,
            n_byte_dec=2,
            swa_window=64,
            skip_weight=0.5,
            byte_memory_type="hash",
            byte_memory_order=7,
            byte_hash_heads=2,
            byte_hash_buckets=12289,
            byte_hash_dim=24,
            byte_memory_dual_gate=True,
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=512,
            core_heads=8,
            core_kv_heads=2,
            core_ffn=1504,
            n_prelude=0,
            n_core_layers=4,
            n_coda=0,
            linear_adapters=True,
            lora_rank=0,
            train_depths=(1,),
            default_eval_depth=1,
            k_backprop=1,
            use_parcae_arloop=False,
            ratio_loss_weight=0.02,
            use_checkpoint=False,
        )
    if preset == "bytehash-v2-sg-20m":
        cfg = get_config("bytehash-v2-20m")
        cfg.name = "bytehash-v2-sg-20m"
        cfg.byte_memory_dual_gate = False
        return cfg
    if preset == "bytehash-v2b-20m":
        cfg = get_config("bytehash-v2-20m")
        cfg.name = "bytehash-v2b-20m"
        cfg.skip_weight = 0.4
        cfg.byte_memory_core_cond_dec = True
        cfg.byte_memory_dropout = 0.15
        return cfg
    if preset == "bytehash-v2c-20m":
        # Milestone 6B Flagship R4c (19.03M params, 6.27M act/B, 2.63x smaller KV than Base-Fair-20M):
        # Exact R4b + order-scaled prime buckets (2053..23003, sum=73,732 => identical 3.54M table budget)
        # + 10% structured memory dropout tuned for 250 MB scale.
        cfg = get_config("bytehash-v2b-20m")
        cfg.name = "bytehash-v2c-20m"
        cfg.byte_hash_buckets_by_order = (2053, 4093, 8191, 16381, 20011, 23003)
        cfg.byte_memory_dropout = 0.10
        return cfg
    if preset == "20m":
        return BReCConfig(
            name="brec-20m",
            seq_len=2048,
            d_byte=256,
            byte_heads=4,
            byte_kv_heads=2,
            byte_ffn=768,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.4,
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=768,
            core_heads=12,
            core_kv_heads=3,
            core_ffn=2560,
            n_prelude=1,
            n_core_layers=2,
            n_coda=1,
            linear_adapters=True,
            lora_rank=8,
            arloop_window=3,
            parcae_dt_logit=-2.2,
            train_depths=(2, 3, 4),
            default_eval_depth=4,
            k_backprop=4,
            ratio_loss_weight=0.02,
            use_checkpoint=True,
        )
    if preset == "38m":
        return BReCConfig(
            name="brec-38m",
            seq_len=2048,
            d_byte=384,
            byte_heads=6,
            byte_kv_heads=2,
            byte_ffn=1024,
            n_byte_enc=2,
            n_byte_dec=2,
            swa_window=64,
            skip_weight=0.5,
            target_chunk_size=5.5,
            max_chunks=512,
            d_core=768,
            core_heads=12,
            core_kv_heads=3,
            core_ffn=2048,
            adapter_ffn=1024,
            n_prelude=1,
            n_core_layers=3,
            n_coda=1,
            linear_adapters=False,
            lora_rank=8,
            parcae_dt_logit=-1.5,
            train_depths=(2, 3, 4),
            k_backprop=4,
            ratio_loss_weight=0.05,
        )
    if preset == "85m":
        return BReCConfig(
            name="brec-85m",
            seq_len=2048,
            d_byte=384,
            byte_heads=6,
            byte_kv_heads=2,
            byte_ffn=1024,
            n_byte_enc=1,
            n_byte_dec=1,
            swa_window=32,
            skip_weight=0.4,
            target_chunk_size=4.5,
            max_chunks=512,
            d_core=1280,
            core_heads=20,
            core_kv_heads=5,
            core_ffn=3456,
            n_prelude=1,
            n_core_layers=3,
            n_coda=1,
            linear_adapters=True,
            lora_rank=8,
            parcae_dt_logit=-2.2,
            train_depths=(2, 3, 4),
            k_backprop=4,
            ratio_loss_weight=0.02,
        )
    if preset == "2b":
        return BReCConfig(
            name="brec-2b",
            seq_len=4096,
            d_byte=512,
            byte_heads=8,
            byte_kv_heads=2,
            byte_ffn=1408,
            n_byte_enc=2,
            n_byte_dec=2,
            swa_window=64,
            skip_weight=0.4,
            target_chunk_size=4.5,
            max_chunks=1024,
            d_core=3072,
            core_heads=24,
            core_kv_heads=6,
            core_ffn=8192,
            n_prelude=1,
            n_core_layers=14,
            n_coda=1,
            linear_adapters=True,
            lora_rank=16,
            parcae_dt_logit=-2.2,
            ratio_loss_weight=0.02,
            rope_base=500000.0,
        )
    if preset == "4b":
        return BReCConfig(
            name="brec-4b",
            seq_len=4096,
            d_byte=768,
            byte_heads=12,
            byte_kv_heads=3,
            byte_ffn=2048,
            n_byte_enc=2,
            n_byte_dec=2,
            swa_window=64,
            skip_weight=0.4,
            target_chunk_size=4.5,
            max_chunks=1024,
            d_core=4096,
            core_heads=32,
            core_kv_heads=8,
            core_ffn=11008,
            n_prelude=1,
            n_core_layers=18,
            n_coda=1,
            linear_adapters=True,
            lora_rank=16,
            parcae_dt_logit=-2.2,
            ratio_loss_weight=0.02,
            rope_base=500000.0,
        )
    raise ValueError(
        f"Unknown preset '{preset}'. Choose from: "
        "tiny, hbyte-20m, bytegram-20m, bytehash-20m, bytehash-v2-20m, bytehash-v2-sg-20m, "
        "bytehash-v2b-20m, bytehash-v2c-20m, 20m, 38m, 85m, 2b, 4b."
    )
