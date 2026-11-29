from typing import Any, Dict, List, Optional, Tuple, Union
import math
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .config import BReCConfig
from .modules import ByteLayer
from .memory import ByteHashMemory, ByteTNGramMemory
from .chunking import DynamicChunker, SmoothDechunker
from .recurrent import ParcaeRecurrentCore
from .loss import soft_mtp_loss, hnet_ratio_loss, boundary_prior_loss


class MultiByteHead(nn.Module):
    """Lightweight future-byte predictor sharing the 256-byte unembedding matrix."""

    def __init__(self, d_byte: int):
        super().__init__()
        self.norm = nn.RMSNorm(d_byte)
        self.fc1 = nn.Linear(d_byte, d_byte, bias=False)
        self.fc2 = nn.Linear(d_byte, d_byte, bias=False)
        self.out_norm = nn.RMSNorm(d_byte)

    def __call__(self, h: mx.array) -> mx.array:
        return self.out_norm(h + self.fc2(nn.silu(self.fc1(self.norm(h)))))


class BReCModel(nn.Module):
    """Unified Tokenizer-Free Byte-Chunk Network (BReC, ByteGram-HNet, ByteHash-HNet-v2/v2b/v2c)."""

    def __init__(self, cfg: BReCConfig):
        super().__init__()
        self.cfg = cfg
        self.byte_emb = nn.Embedding(cfg.vocab_size, cfg.d_byte)

        self.byte_encoder = [
            ByteLayer(
                cfg.d_byte,
                cfg.byte_heads,
                cfg.byte_kv_heads,
                cfg.byte_ffn,
                cfg.swa_window,
                cfg.conv_kernel,
                cfg.rope_base,
            )
            for _ in range(cfg.n_byte_enc)
        ]

        # Stage 1.5: Optional O(1) Conditional Byte Memory (Single or Shared Dual-Gate)
        if cfg.byte_memory_type == "tngram":
            self.byte_memory: Optional[nn.Module] = ByteTNGramMemory(
                cfg.d_byte,
                max_order=cfg.byte_memory_order,
                rank=cfg.byte_memory_rank,
            )
        elif cfg.byte_memory_type == "hash":
            self.byte_memory = ByteHashMemory(
                cfg.d_byte,
                max_order=cfg.byte_memory_order,
                num_heads=cfg.byte_hash_heads,
                num_buckets=cfg.byte_hash_buckets,
                buckets_by_order=cfg.byte_hash_buckets_by_order,
                table_dim=cfg.byte_hash_dim,
                dual_gate=cfg.byte_memory_dual_gate,
            )
        else:
            self.byte_memory = None

        self.chunker = DynamicChunker(cfg.d_byte, cfg.target_chunk_size, cfg.max_chunks)
        self.up_proj = nn.Linear(cfg.d_byte, cfg.d_core, bias=False)
        if cfg.enable_v2_memory_hook:
            self.v2_mem_gate = mx.array(0.0)

        self.core = ParcaeRecurrentCore(cfg)
        self.down_proj = nn.Linear(cfg.d_core, cfg.d_byte, bias=False)

        self.dechunker = SmoothDechunker(cfg.d_byte, skip_weight=cfg.skip_weight)
        self.byte_decoder = [
            ByteLayer(
                cfg.d_byte,
                cfg.byte_heads,
                cfg.byte_kv_heads,
                cfg.byte_ffn,
                cfg.swa_window,
                cfg.conv_kernel,
                cfg.rope_base,
            )
            for _ in range(cfg.n_byte_dec)
        ]
        self.final_norm = nn.RMSNorm(cfg.d_byte)
        self.mtp_heads = [MultiByteHead(cfg.d_byte) for _ in range(cfg.mtp_heads)]

    def forward_hidden(
        self,
        byte_ids: mx.array,
        num_loops: Optional[int] = None,
        training: bool = True,
        kv_override: Optional[List[Tuple[mx.array, mx.array]]] = None,
        return_final_kv: bool = False,
        halt_tol: Optional[float] = None,
        ablate_memory: bool = False,
        ablate_dec_gate: bool = False,
    ) -> Tuple[mx.array, List[mx.array], Dict[str, Any]]:
        R = num_loops if num_loops is not None else self.cfg.default_eval_depth

        z = self.byte_emb(byte_ids)
        for layer in self.byte_encoder:
            z = layer(z)

        m_shared: Optional[mx.array] = None
        mem_aux: Optional[Dict[str, mx.array]] = None
        if (self.byte_memory is not None) and (not ablate_memory):
            m_shared = self.byte_memory.lookup(byte_ids, z.dtype)
            if training and self.cfg.byte_memory_dropout > 0.0:
                keep_prob = 1.0 - self.cfg.byte_memory_dropout
                keep = (
                    mx.random.uniform(shape=(byte_ids.shape[0], byte_ids.shape[1], 1)) < keep_prob
                ).astype(m_shared.dtype)
                m_shared = m_shared * (keep / mx.array(keep_prob, dtype=m_shared.dtype))
            z, alpha_enc = self.byte_memory.apply_enc_gate(z, m_shared)
            mem_aux = {
                "gate_alpha": alpha_enc,
                "gate_mean": mx.mean(alpha_enc.astype(mx.float32)),
            }

        chunks, chunk_aux = self.chunker(z)
        c_in = self.up_proj(chunks)

        c_out, core_stats = self.core(
            c_in,
            chunk_mask=chunk_aux["chunk_mask"],
            num_loops=R,
            training=training,
            kv_override=kv_override,
            return_final_kv=return_final_kv,
            halt_tol=halt_tol,
        )

        y_chunk = self.down_proj(c_out)
        if self.cfg.byte_memory_core_cond_dec:
            h, y_core = self.dechunker(y_chunk, z, chunk_aux, return_parts=True)
        else:
            h = self.dechunker(y_chunk, z, chunk_aux)
            y_core = None

        if (
            (self.byte_memory is not None)
            and (m_shared is not None)
            and getattr(self.byte_memory, "dual_gate", False)
            and (not ablate_dec_gate)
        ):
            dec_q = y_core if self.cfg.byte_memory_core_cond_dec else None
            h, alpha_dec = self.byte_memory.apply_dec_gate(h, m_shared, query=dec_q)
            assert mem_aux is not None
            mem_aux["dec_gate_alpha"] = alpha_dec
            mem_aux["dec_gate_mean"] = mx.mean(alpha_dec.astype(mx.float32))

        for layer in self.byte_decoder:
            h = layer(h)

        ntp_h = self.final_norm(h)
        mtp_hs = [head(h) for head in self.mtp_heads]

        info = {
            "chunk_aux": chunk_aux,
            "core_stats": core_stats,
            "mem_aux": mem_aux,
            "chunk_shape": chunks.shape,
        }
        return ntp_h, mtp_hs, info

    def __call__(
        self,
        byte_ids: mx.array,
        num_loops: Optional[int] = None,
        training: bool = False,
        kv_override: Optional[List[Tuple[mx.array, mx.array]]] = None,
        return_final_kv: bool = False,
        halt_tol: Optional[float] = None,
        ablate_memory: bool = False,
        ablate_dec_gate: bool = False,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        ntp_h, _, info = self.forward_hidden(
            byte_ids,
            num_loops=num_loops,
            training=training,
            kv_override=kv_override,
            return_final_kv=return_final_kv,
            halt_tol=halt_tol,
            ablate_memory=ablate_memory,
            ablate_dec_gate=ablate_dec_gate,
        )
        logits = ntp_h @ self.byte_emb.weight.T
        return logits, info

    def compute_loss(
        self,
        byte_ids: mx.array,
        num_loops: Optional[int] = None,
        prior_weight: Union[float, mx.array] = 0.0,
        is_soft_mtp: bool = True,
        training: bool = True,
        use_prior: Optional[bool] = None,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        ntp_h, mtp_hs, info = self.forward_hidden(byte_ids, num_loops=num_loops, training=training)

        targets = byte_ids[:, 1:]
        ntp_h_sup = ntp_h[:, :-1, :]
        mtp_hs_sup = [h[:, :-1, :] for h in mtp_hs]

        lm_loss, lm_metrics = soft_mtp_loss(
            ntp_h_sup,
            mtp_hs_sup,
            self.byte_emb.weight,
            targets,
            mtp_weight=self.cfg.mtp_weight,
            is_soft=is_soft_mtp,
        )

        chunk_aux = info["chunk_aux"]
        r_loss = hnet_ratio_loss(chunk_aux["p_all"], chunk_aux["b_all"], self.cfg.target_chunk_size)
        total = lm_loss + self.cfg.ratio_loss_weight * r_loss

        if use_prior is None:
            compute_prior = isinstance(prior_weight, mx.array) or (prior_weight > 0.0)
        else:
            compute_prior = use_prior

        if compute_prior:
            p_loss = boundary_prior_loss(chunk_aux["logits_all"], byte_ids)
            total = total + prior_weight * p_loss
        else:
            p_loss = mx.array(0.0, dtype=mx.float32)

        bpb = lm_metrics["ntp_loss"] / math.log(2.0)
        metrics = {
            "total_loss": total,
            "ntp_loss": lm_metrics["ntp_loss"],
            "mtp_loss": lm_metrics["mtp_loss"],
            "bpb": bpb,
            "ratio_loss": r_loss,
            "prior_loss": p_loss,
            "mean_chunk_size": chunk_aux["mean_chunk_size"],
            "overflow_frac": chunk_aux["overflow_frac"],
            "spectral_radius": info["core_stats"]["spectral_radius"],
            "final_drift": info["core_stats"]["final_drift"],
        }
        return total, metrics

    def compute_benice_loss(
        self,
        byte_ids: mx.array,
        num_loops: int = 4,
        kv_loss_weight: float = 0.5,
        is_soft_mtp: bool = True,
    ) -> Tuple[mx.array, Dict[str, Any]]:
        ntp_h, mtp_hs, info = self.forward_hidden(
            byte_ids, num_loops=num_loops, training=True, return_final_kv=True
        )
        targets = byte_ids[:, 1:]
        lm_loss, lm_metrics = soft_mtp_loss(
            ntp_h[:, :-1, :],
            [h[:, :-1, :] for h in mtp_hs],
            self.byte_emb.weight,
            targets,
            mtp_weight=self.cfg.mtp_weight,
            is_soft=is_soft_mtp,
        )

        raw_kv = info["core_stats"]["final_kv"]
        detached_kv = [(mx.stop_gradient(k), mx.stop_gradient(v)) for k, v in raw_kv]

        ntp_h_sh, _, _ = self.forward_hidden(
            byte_ids, num_loops=num_loops, training=True, kv_override=detached_kv
        )
        sh_logits = ntp_h_sh[:, :-1, :] @ self.byte_emb.weight.T
        shared_kv_loss = nn.losses.cross_entropy(sh_logits, targets, reduction="mean")

        chunk_aux = info["chunk_aux"]
        r_loss = hnet_ratio_loss(chunk_aux["p_all"], chunk_aux["b_all"], self.cfg.target_chunk_size)
        total = lm_loss + kv_loss_weight * shared_kv_loss + self.cfg.ratio_loss_weight * r_loss

        metrics = {
            "total_loss": total,
            "ntp_loss": lm_metrics["ntp_loss"],
            "shared_kv_loss": shared_kv_loss,
            "bpb": lm_metrics["ntp_loss"] / math.log(2.0),
            "shared_kv_bpb": shared_kv_loss / math.log(2.0),
            "mean_chunk_size": chunk_aux["mean_chunk_size"],
            "overflow_frac": chunk_aux["overflow_frac"],
            "spectral_radius": info["core_stats"]["spectral_radius"],
            "final_drift": info["core_stats"]["final_drift"],
        }
        return total, metrics

    def count_parameters(self) -> Dict[str, int]:
        def _count(module: Optional[nn.Module]) -> int:
            if module is None:
                return 0
            return sum(v.size for _, v in tree_flatten(module.parameters()))

        total = _count(self)
        mem_total = _count(self.byte_memory)
        return {
            "total": total,
            "byte_io_and_chunker": (
                _count(self.byte_emb)
                + sum(_count(m) for m in self.byte_encoder)
                + _count(self.chunker)
                + _count(self.up_proj)
                + _count(self.down_proj)
                + _count(self.dechunker)
                + sum(_count(m) for m in self.byte_decoder)
                + _count(self.final_norm)
                + sum(_count(m) for m in self.mtp_heads)
            ),
            "byte_memory": mem_total,
            "recurrent_core_total": _count(self.core),
        }

    def estimate_active_params_per_byte(self, mean_loops: Optional[float] = None) -> float:
        def _count(module: nn.Module) -> int:
            return sum(v.size for _, v in tree_flatten(module.parameters()))

        counts = self.count_parameters()
        R = mean_loops if mean_loops is not None else (sum(self.cfg.train_depths) / len(self.cfg.train_depths))
        byte_params = counts["byte_io_and_chunker"]

        active_mem = 0
        if self.byte_memory is not None:
            active_mem = _count(self.byte_memory.mem_proj) + _count(self.byte_memory.gate)
            if getattr(self.byte_memory, "dual_gate", False):
                active_mem += _count(self.byte_memory.dec_gate)

        per_layer_core = _count(self.core.core_layers[0]) if self.core.core_layers else 0
        prelude_coda = sum(_count(m) for m in self.core.prelude) + sum(_count(m) for m in self.core.coda)
        active_core_per_chunk = prelude_coda + (per_layer_core * len(self.core.core_layers) * R)
        return byte_params + active_mem + (active_core_per_chunk / self.cfg.target_chunk_size)
