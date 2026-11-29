"""
Surgical X-Ray for BReC & ByteHash-HNet-v2 / v2b (Milestone 6A):
  1. Learned internal parameters (chunker, dechunker, core, Enc/Dec Engram Gates).
  2. Component Ablation (Full vs ZERO DEC GATE vs ZERO MEMORY vs R=0 vs ZERO CORE vs ZERO SKIP).
  3. Learned dynamic chunks & Dual Engram Gate Telemetry (alpha_enc & alpha_dec across domains).
  4. Long-Range Cross-Chunk Sensitivity Probe (140-byte gap > 2*W=128).
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from brec import BReCModel, get_config
from brec.data import ByteShardDataset


def _conv_weight_rms(gate_mod: nn.Module) -> float:
    cm = getattr(gate_mod.post_conv, "conv", gate_mod.post_conv)
    return float(mx.sqrt(mx.mean(cm.weight ** 2)).item())


def _forward_probe(
    model: BReCModel,
    byte_ids: mx.array,
    num_loops: int = 1,
    zero_core: bool = False,
    zero_skip: bool = False,
    zero_memory: bool = False,
    zero_dec_gate: bool = False,
) -> mx.array:
    z = model.byte_emb(byte_ids)
    for layer in model.byte_encoder:
        z = layer(z)

    m_shared: Optional[mx.array] = None
    if (model.byte_memory is not None) and (not zero_memory):
        m_shared = model.byte_memory.lookup(byte_ids, z.dtype)
        z, _ = model.byte_memory.apply_enc_gate(z, m_shared)

    chunks, chunk_aux = model.chunker(z)
    c_in = model.up_proj(chunks)

    if zero_core:
        y_chunk = mx.zeros_like(chunks)
    else:
        c_out, _ = model.core(c_in, chunk_mask=chunk_aux["chunk_mask"], num_loops=num_loops, training=False)
        y_chunk = model.down_proj(c_out)

    z_skip = mx.zeros_like(z) if zero_skip else z
    if model.cfg.byte_memory_core_cond_dec:
        h, y_core = model.dechunker(y_chunk, z_skip, chunk_aux, return_parts=True)
    else:
        h = model.dechunker(y_chunk, z_skip, chunk_aux)
        y_core = None

    if (
        (model.byte_memory is not None)
        and (m_shared is not None)
        and getattr(model.byte_memory, "dual_gate", False)
        and (not zero_dec_gate)
    ):
        dec_q = y_core if model.cfg.byte_memory_core_cond_dec else None
        h, _ = model.byte_memory.apply_dec_gate(h, m_shared, query=dec_q)

    for layer in model.byte_decoder:
        h = layer(h)

    ntp_h = model.final_norm(h)
    return ntp_h @ model.byte_emb.weight.T


def measure_bpb(
    model: BReCModel,
    ds: ByteShardDataset,
    num_loops: int = 1,
    zero_core: bool = False,
    zero_skip: bool = False,
    zero_memory: bool = False,
    zero_dec_gate: bool = False,
    max_batches: int = 8,
) -> float:
    bpbs: List[float] = []
    for batch in ds.iter_eval_batches(4, max_batches=max_batches):
        logits = _forward_probe(
            model,
            batch,
            num_loops=num_loops,
            zero_core=zero_core,
            zero_skip=zero_skip,
            zero_memory=zero_memory,
            zero_dec_gate=zero_dec_gate,
        )
        loss = nn.losses.cross_entropy(logits[:, :-1, :], batch[:, 1:], reduction="mean")
        mx.eval(loss)
        bpbs.append(float(loss.item()) / math.log(2.0))
    return sum(bpbs) / max(1, len(bpbs))


def visualize_chunks_and_gates(model: BReCModel, text: str, default_R: int = 1):
    raw = text.encode("utf-8")
    x = mx.array(list(raw), dtype=mx.int32)[None, :]
    _, _, info = model.forward_hidden(x, num_loops=default_R, training=False)
    aux = info["chunk_aux"]
    maux = info.get("mem_aux")
    to_eval = [aux["b_all"]]
    if maux is not None:
        to_eval.append(maux["gate_mean"])
        if "dec_gate_mean" in maux:
            to_eval.append(maux["dec_gate_mean"])
    mx.eval(*to_eval)

    enc_a = float(maux["gate_mean"].item()) if maux is not None else None
    dec_a = float(maux["dec_gate_mean"].item()) if (maux is not None and "dec_gate_mean" in maux) else None

    b = [int(v) for v in aux["b_all"][0].tolist()]
    pieces = []
    cur = bytearray()
    for i, byte_val in enumerate(raw):
        if i > 0 and b[i] == 1:
            pieces.append(cur.decode("utf-8", errors="replace"))
            cur = bytearray()
        cur.append(byte_val)
    if cur:
        pieces.append(cur.decode("utf-8", errors="replace"))
    return "|".join(pieces), enc_a, dec_a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--ckpt-name", type=str, default="model.safetensors")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    run_meta = json.loads((run_dir / "run_meta.json").read_text())
    data_meta = json.loads((data_dir / "meta.json").read_text())

    cfg = get_config(run_meta["preset"])
    if run_meta.get("plain_loop", False):
        cfg.use_parcae_arloop = False
    if "seq_len" in run_meta:
        cfg.seq_len = int(run_meta["seq_len"])
    model = BReCModel(cfg)
    if run_meta.get("use_bf16", False):
        model.set_dtype(mx.bfloat16)
    model.load_weights(str(run_dir / args.ckpt_name))
    mx.eval(model.parameters())

    default_R = int(run_meta["fixed_loops"]) if run_meta.get("fixed_loops") is not None else cfg.default_eval_depth
    print(f"=== X-RAY: {run_dir} ({args.ckpt_name}, preset={run_meta['preset']}, default_R={default_R}) ===")
    print("=== 1. LEARNED INTERNAL PARAMETERS ===")
    print(f"  chunker.logit_scale     = {float(model.chunker.logit_scale.item()):.4f}")
    print(f"  chunker.logit_threshold = {float(model.chunker.logit_threshold.item()):.4f}")
    print(f"  dechunker.out_proj  rms = {float(mx.sqrt(mx.mean(model.dechunker.out_proj.weight**2)).item()):.4f}")
    print(f"  core.core_out_scale     = {float(model.core.core_out_scale.item()):.4f}")
    if model.byte_memory is not None:
        wv_rms = float(mx.sqrt(mx.mean(model.byte_memory.gate.w_v.weight ** 2)).item())
        print(
            f"  byte_memory.type        = {cfg.byte_memory_type} "
            f"(dual_gate={cfg.byte_memory_dual_gate}, core_cond_dec={cfg.byte_memory_core_cond_dec}, drop={cfg.byte_memory_dropout})"
        )
        print(f"  enc_gate: w_v rms={wv_rms:.4f} | conv rms={_conv_weight_rms(model.byte_memory.gate):.4f}")
        if getattr(model.byte_memory, "dual_gate", False):
            dwv_rms = float(mx.sqrt(mx.mean(model.byte_memory.dec_gate.w_v.weight ** 2)).item())
            print(f"  dec_gate: w_v rms={dwv_rms:.4f} | conv rms={_conv_weight_rms(model.byte_memory.dec_gate):.4f}")

    print("\n=== 2. SURGICAL COMPONENT ABLATION (BPB, lower is better) ===")
    shards: Dict[str, ByteShardDataset] = {}
    for name in ("val_edu", "val_code", "val_algo_id", "val_algo_ood"):
        if name in data_meta["shards"]:
            shards[name] = ByteShardDataset(data_meta["shards"][name]["byte_path"], cfg.seq_len, seed=0)

    header = f"  {'Probe':24s}" + "".join(f" | {n:12s}" for n in shards)
    print(header)
    print("  " + "-" * (len(header) - 2))

    probes = [(f"Full Model (R={default_R})", default_R, False, False, False, False)]
    if (model.byte_memory is not None) and getattr(model.byte_memory, "dual_gate", False):
        probes.append(("ZERO DEC GATE (Enc only)", default_R, False, False, False, True))
    if model.byte_memory is not None:
        probes.append(("ZERO MEMORY (Both OFF)", default_R, False, False, True, True))
    probes.extend(
        [
            ("R=0 (Zero Core Layers)", 0, False, False, False, False),
            ("ZERO CORE (Skip only)", default_R, True, False, False, False),
            ("ZERO SKIP (Core only)", default_R, False, True, False, False),
        ]
    )

    for label, R, zc, zs, zm, zdg in probes:
        vals = [
            measure_bpb(
                model, ds, num_loops=R, zero_core=zc, zero_skip=zs, zero_memory=zm, zero_dec_gate=zdg
            )
            for ds in shards.values()
        ]
        row = f"  {label:24s}" + "".join(f" | {v:12.4f}" for v in vals)
        print(row)

    print("\n=== 3. LEARNED DYNAMIC CHUNKS & DUAL ENGRAM GATES ===")
    samples = [
        ("English", "The quick brown fox jumps over the lazy dog because education matters."),
        ("Python ", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n"),
        ("Algo   ", "S=3; +4 *2 +7 -> 1\nADD 4829 + 7395 = 12224\n"),
        ("Digits ", "4829173650 9182736451 3948571029 8472910384"),
    ]
    for tag, txt in samples:
        vis, ea, da = visualize_chunks_and_gates(model, txt, default_R=default_R)
        vis = vis.replace("\n", "\\n")
        if ea is not None and da is not None:
            g_str = f" [enc={ea:.3f}|dec={da:.3f}]"
        elif ea is not None:
            g_str = f" [enc={ea:.3f}]"
        else:
            g_str = ""
        print(f"  [{tag}]{g_str} {vis}")

    print("\n=== 4. LONG-RANGE CROSS-CHUNK SENSITIVITY PROBE (140-byte gap > 2*W=128) ===")
    filler = b"    # long filler comment line pushing well past the 128-byte local byte decoder sliding window 1234567890abcdef1234567890\n"
    p_a = b"def alpha_metric_value():\n" + filler + b"    return "
    p_b = b"def omega_metric_value():\n" + filler + b"    return "
    xa = mx.array(list(p_a), dtype=mx.int32)[None, :]
    xb = mx.array(list(p_b), dtype=mx.int32)[None, :]
    for label, R, zc in [("ZERO CORE (Skip only)", default_R, True), (f"Full Core (R={default_R})", default_R, False)]:
        la = _forward_probe(model, xa, num_loops=R, zero_core=zc)[0, -1, :]
        lb = _forward_probe(model, xb, num_loops=R, zero_core=zc)[0, -1, :]
        diff = float(mx.mean(mx.abs(la - lb)).item())
        print(f"  {label:24s} | 140-byte-distant logit diff = {diff:.5f}")


if __name__ == "__main__":
    main()
