"""
Milestone 71C — Format-Generalizing SFT v7.1 for BReC-DM6L-v2-91M-Instruct (~21 min):
Directly attacks the two failures exposed by Milestone 71B with STRICT zero contamination:
  1. Replaces single-template DocQA with 8 diverse natural record formats (prose, JSON, YAML,
     pipe-table, memo bullet, colon-spec, log-line, [CONFIG]), varied 3-6 digit / alphanumeric
     values, and 8 varied Q&A phrasings — 100% disjoint from RULER-lite & _EVAL_DOC_*.
  2. Adds 1-to-3-hop pointer-chain scratchpad examples using disjoint variable names & syntax
     (`set/alias/link` -> compact 1-line trace) to test zero-shot transfer to RULER VT-2Hop.
  3. Fixes SFT v7's replay imbalance via 0.30*g_sft + 0.70*g_rep + clean aligned long-batch draw.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.amp_trainer import to_bf16, to_fp32
from brec.amp_trainer_v2 import build_v2_multi_optimizer
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.posttrain_v4_qa import STOP_MARKER, _BUILTIN_SYSTEMS_QA, _TRAIN_DOC_FILLER, format_qa_prompt
from scripts.run_m50_dm6l_50m_1500m import load_1500mb_mc16k_data
from scripts.run_m64_brec_bridge_shootout import eval_shard_bpb_exact
from scripts.run_m67_active_bridge_shootout import GROW_D_TOTAL, measure_engram_wakeup
from scripts.run_m70_91m_sftv6 import BASE_91M_CKPT, _load_clean_sft_v6_pools
from scripts.run_m71b_91m_sftv7 import (
    LONG_SEQ_LEN,
    _read_ssmax_means,
    _zero_ssmax_grads,
    compute_masked_sft_loss,
    encode_masked_pair,
    eval_model_rigorous,
    gen_train_doc_qa_pair,
    split_kv_retrieval_pair,
)

OUT_DIR = Path("runs/m71c_91m_sftv7_1")

# 100% disjoint from _EVAL_DOC_* and _RULER_*
_DIVERSE_KEYS = [
    "invoice_ref", "cluster_port", "sensor_gain", "ledger_batch",
    "router_vlan", "backup_slot", "ticket_seq", "module_rev",
    "depot_zone", "meter_id", "kernel_tag", "packet_crc",
    "engine_rpm", "beacon_ch", "relay_bus", "vault_tier",
    "bridge_pin", "feeder_num", "sector_idx", "spool_id",
]

_DIVERSE_FILLER = list(_TRAIN_DOC_FILLER) + [
    "Quarterly warehouse audits reconciled pallet weights across all regional freight corridors.",
    "Power distribution monitors logged stable inverter voltage throughout the overnight window.",
    "Firmware builds passed deterministic checksum verification before staging onto test racks.",
    "Thermal imaging sensors reported steady airflow across the upper cooling manifold.",
    "Telemetry collectors rotated compressed archive segments without dropping incoming frames.",
    "Inventory manifests listed spare optical transceivers stored in the northern annex.",
]

_PTR_VARS = [
    "reg_a", "reg_b", "reg_c", "reg_d", "reg_e", "reg_f",
    "slot_0", "slot_1", "slot_2", "slot_3", "slot_4", "slot_5",
    "node_x", "node_y", "node_z", "node_w", "node_u", "node_v",
    "cell_p", "cell_q", "cell_r", "cell_s", "cell_m", "cell_n",
]


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sample_value(rng: random.Random) -> Tuple[str, str]:
    """Returns (value_str, value_noun) across 3-6 digit numbers and short alphanumeric IDs."""
    u = rng.random()
    if u < 0.30:
        return str(rng.randint(1000, 9999)), rng.choice(["value", "number", "4-digit number", "ID"])
    if u < 0.65:
        return str(rng.randint(10000, 99999)), rng.choice(["number", "identifier", "serial", "pin", "value"])
    if u < 0.85:
        return str(rng.randint(100000, 999999)), rng.choice(["6-digit number", "token", "serial number"])
    prefix = rng.choice(["AX", "BK", "CR", "DT", "FX", "KZ", "MN", "QX"])
    return f"{prefix}-{rng.randint(100, 999)}", rng.choice(["tag", "label", "identifier", "reference"])


def _format_fact_line(rng: random.Random, style: int, k: str, v: str) -> str:
    if style == 0:
        return f"Item {k} has identifier {v}."
    if style == 1:
        return f'{{"field": "{k}", "val": "{v}"}}'
    if style == 2:
        return f"- {k}: {v}"
    if style == 3:
        return f"| {k} | {v} |"
    if style == 4:
        return f"LOGINFO key={k} value={v}"
    if style == 5:
        return f"For {k}, the recorded number is {v}."
    if style == 6:
        return f"Note ({k}) -> {v}"
    return f"[CONFIG] {k} = {v}"


def gen_diverse_doc_qa_pair(
    rng: random.Random,
    min_bytes: int = 380,
    max_bytes: int = 1650,
    n_decoys: int = 3,
) -> Tuple[str, str]:
    """Diverse natural-format multi-key retrieval strictly disjoint from RULER-lite & _EVAL_DOC_*."""
    n_keys = min(len(_DIVERSE_KEYS), n_decoys + 1)
    keys = rng.sample(_DIVERSE_KEYS, n_keys)
    vals: List[str] = []
    nouns: List[str] = []
    while len(vals) < n_keys:
        v, noun = _sample_value(rng)
        if v not in vals:
            vals.append(v)
            nouns.append(noun)

    t_idx = rng.randint(0, n_keys - 1)
    tk, tv, tnoun = keys[t_idx], vals[t_idx], nouns[t_idx]
    style = rng.randint(0, 7)

    target_bytes = rng.randint(min_bytes, max(min_bytes + 80, max_bytes - 240))
    seg_bytes = max(64, target_bytes // (n_keys + 1))
    lines: List[str] = []
    for i in range(n_keys):
        cur = 0
        while cur < seg_bytes:
            s = rng.choice(_DIVERSE_FILLER)
            lines.append(s)
            cur += len(s) + 1
        lines.append(_format_fact_line(rng, style, keys[i], vals[i]))
    cur = 0
    while cur < seg_bytes:
        s = rng.choice(_DIVERSE_FILLER)
        lines.append(s)
        cur += len(s) + 1

    hdr = rng.choice(["Document:", "Context:", "Report:", "Excerpt:", "Log:"])
    q_templates = [
        f"Question: What is the {tnoun} for {tk}?",
        f"Question: Extract the {tnoun} associated with {tk}.",
        f"Question: According to the text, what is {tk}?",
        f"Question: Find the value stored under {tk}.",
        f"Question: Which {tnoun} corresponds to {tk}?",
    ]
    a_templates = [
        f"{tv}",
        f"The {tnoun} for {tk} is {tv}.",
        f"{tk}: {tv}",
        f"Based on the document, {tk} is {tv}.",
    ]
    user_msg = f"{hdr}\n" + "\n".join(lines) + "\n\n" + rng.choice(q_templates)
    prompt = format_qa_prompt(user_msg)
    resp = rng.choice(a_templates) + f"\n{STOP_MARKER}\n"
    return prompt, resp


def gen_train_pointer_chain_pair(
    rng: random.Random,
    min_bytes: int = 420,
    max_bytes: int = 1650,
    hops: int = 2,
) -> Tuple[str, str]:
    """1-to-3 hop pointer indirection with compact scratchpad trace (disjoint syntax & vars from RULER VT)."""
    need = (hops + 1) * 2
    vs = rng.sample(_PTR_VARS, need)
    t_chain = vs[: hops + 1]
    d_chain = vs[hops + 1 :]
    tv = str(rng.randint(1000, 99999))
    dv = str(rng.randint(1000, 99999))
    while dv == tv:
        dv = str(rng.randint(1000, 99999))

    syntax = rng.randint(0, 2)

    def _stmt_val(var: str, val: str) -> str:
        if syntax == 0:
            return f"Set {var} to {val}."
        if syntax == 1:
            return f"let {var} = {val};"
        return f"Register {var} holds {val}."

    def _stmt_alias(dst: str, src: str) -> str:
        if syntax == 0:
            return f"Link {dst} to {src}."
        if syntax == 1:
            return f"let {dst} = {src};"
        return f"Register {dst} copies {src}."

    events = [_stmt_val(d_chain[0], dv), _stmt_val(t_chain[0], tv)]
    for h in range(1, hops + 1):
        events.append(_stmt_alias(d_chain[h], d_chain[h - 1]))
        events.append(_stmt_alias(t_chain[h], t_chain[h - 1]))

    target_bytes = rng.randint(min_bytes, max(min_bytes + 80, max_bytes - 240))
    seg_bytes = max(56, target_bytes // (len(events) + 1))
    lines: List[str] = []
    for ev in events:
        cur = 0
        while cur < seg_bytes:
            s = rng.choice(_DIVERSE_FILLER)
            lines.append(s)
            cur += len(s) + 1
        lines.append(ev)
    cur = 0
    while cur < seg_bytes:
        s = rng.choice(_DIVERSE_FILLER)
        lines.append(s)
        cur += len(s) + 1

    target_var = t_chain[-1]
    q_str = rng.choice([
        f"Question: Resolve the final numeric value of {target_var}.",
        f"Question: After all updates, what number is stored in {target_var}?",
        f"Question: Trace the references to find the value of {target_var}.",
    ])
    rev_chain = " -> ".join(reversed(t_chain))
    resp = f"Trace: {rev_chain} = {tv}.\n{STOP_MARKER}\n"
    prompt = format_qa_prompt("Log:\n" + "\n".join(lines) + "\n\n" + q_str)
    return prompt, resp


def build_sft_v7_1_windows(
    tokenizer: Tokenizer,
    replay_tokens: np.ndarray,
    seq_len: int,
    n_short_windows: int = 10000,
    n_long_windows: int = 700,
    seed: int = 71101,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    rng = random.Random(seed)
    py_pool, gen_pool = _load_clean_sft_v6_pools()
    sep_ids = list(tokenizer.encode("\n\n").ids)

    packed_ids: List[List[int]] = []
    packed_msk: List[List[int]] = []
    cur_ids: List[int] = []
    cur_msk: List[int] = []

    def _push_pair(prompt_s: str, resp_s: str):
        nonlocal cur_ids, cur_msk
        ids, msk = encode_masked_pair(tokenizer, prompt_s, resp_s)
        if len(ids) >= seq_len:
            ids = ids[-seq_len:]
            msk = msk[-seq_len:]
        if len(cur_ids) + len(ids) + len(sep_ids) > seq_len:
            if cur_ids and sum(cur_msk) > 0:
                pad_need = seq_len - len(cur_ids)
                if pad_need > 0:
                    pad = (sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))[:pad_need]
                    cur_ids.extend(pad)
                    cur_msk.extend([0] * pad_need)
                packed_ids.append(cur_ids[:seq_len])
                packed_msk.append(cur_msk[:seq_len])
            cur_ids = list(ids)
            cur_msk = list(msk)
        else:
            if cur_ids:
                cur_ids.extend(sep_ids)
                cur_msk.extend([0] * len(sep_ids))
            cur_ids.extend(ids)
            cur_msk.extend(msk)

    while len(packed_ids) < n_short_windows:
        u = rng.random()
        if u < 0.28:
            p, r = gen_diverse_doc_qa_pair(rng, min_bytes=380, max_bytes=1650, n_decoys=rng.choice([1, 2, 3, 4]))
            _push_pair(p, r)
        elif u < 0.40:
            p, r = gen_train_doc_qa_pair(rng, min_bytes=400, max_bytes=1650, n_decoys=rng.choice([1, 2]))
            _push_pair(p, r)
        elif u < 0.54:
            p, r = gen_train_pointer_chain_pair(rng, min_bytes=420, max_bytes=1650, hops=rng.choice([1, 2, 2, 3]))
            _push_pair(p, r)
        elif u < 0.72:
            p, r = split_kv_retrieval_pair(rng, max_bytes=1650)
            _push_pair(p, r)
        elif u < 0.88:
            q, a = rng.choice(py_pool) if (py_pool and rng.random() < 0.94) else rng.choice(_BUILTIN_SYSTEMS_QA)
            _push_pair(format_qa_prompt(q), f"{a.strip()}\n{STOP_MARKER}\n")
        else:
            q, a = rng.choice(gen_pool) if (gen_pool and rng.random() < 0.90) else rng.choice(_BUILTIN_SYSTEMS_QA)
            _push_pair(format_qa_prompt(q), f"{a.strip()}\n{STOP_MARKER}\n")

    sft_ids = np.asarray(packed_ids[:n_short_windows], dtype=np.uint16)
    sft_msk = np.asarray(packed_msk[:n_short_windows], dtype=np.uint8)

    # Organic 3.4 KB - 5.6 KB (LONG_SEQ_LEN=2048) diverse multi-key + pointer-chain curriculum
    long_ids_l: List[List[int]] = []
    long_msk_l: List[List[int]] = []
    for _ in range(n_long_windows):
        u = rng.random()
        if u < 0.45:
            p, r = gen_diverse_doc_qa_pair(rng, min_bytes=3400, max_bytes=5600, n_decoys=rng.choice([2, 3, 4]))
        elif u < 0.65:
            p, r = gen_train_doc_qa_pair(rng, min_bytes=3400, max_bytes=5600, n_decoys=rng.choice([2, 3]))
        elif u < 0.85:
            p, r = gen_train_pointer_chain_pair(rng, min_bytes=3200, max_bytes=5400, hops=rng.choice([1, 2, 2]))
        else:
            p, r = split_kv_retrieval_pair(rng, max_bytes=5400)
        ids, msk = encode_masked_pair(tokenizer, p, r)
        if len(ids) > LONG_SEQ_LEN:
            ids = ids[-LONG_SEQ_LEN:]
            msk = msk[-LONG_SEQ_LEN:]
        elif len(ids) < LONG_SEQ_LEN:
            pad_need = LONG_SEQ_LEN - len(ids)
            pad = (sep_ids * ((pad_need // max(1, len(sep_ids))) + 1))[:pad_need]
            ids.extend(pad)
            msk.extend([0] * pad_need)
        long_ids_l.append(ids)
        long_msk_l.append(msk)
    long_ids = np.asarray(long_ids_l, dtype=np.uint16)
    long_msk = np.asarray(long_msk_l, dtype=np.uint8)

    n_rep_avail = (len(replay_tokens) - 1) // seq_len
    n_rep = min(n_short_windows, n_rep_avail)
    start_win = max(0, n_rep_avail - n_rep)
    rep_rng = np.random.default_rng(seed + 71)
    win_ids = rep_rng.permutation(n_rep) + start_win
    rep_ids = np.empty((n_rep, seq_len), dtype=np.uint16)
    for i, w in enumerate(win_ids):
        off = int(w) * seq_len
        rep_ids[i] = replay_tokens[off : off + seq_len]

    stats = {
        "py_pool_size": len(py_pool),
        "gen_pool_size": len(gen_pool),
        "short_windows": int(len(sft_ids)),
        "long_windows": int(len(long_ids)),
        "short_assistant_token_pct": round(100.0 * float(sft_msk.mean()), 2),
        "long_assistant_token_pct": round(100.0 * float(long_msk.mean()), 2),
    }
    return sft_ids, sft_msk, long_ids, long_msk, rep_ids, stats


def train_sft_v7_1(tok: Tokenizer, tr: np.ndarray, vc: np.ndarray, vb_np: np.ndarray, lens_np: np.ndarray, seq_len: int) -> Tuple[Path, Dict[str, Any]]:
    ckpt_path = OUT_DIR / "model.safetensors"
    meta_path = OUT_DIR / "train_meta.json"
    if ckpt_path.exists() and meta_path.exists():
        print(f"[{_ts()}] Reusing trained SFT v7.1 checkpoint at {ckpt_path}")
        return ckpt_path, json.loads(meta_path.read_text())

    seed = 42
    total_steps = 1400
    peak_lr, adam_lr = 1.4e-4, 8.5e-5
    ssmax_lr = 2.5e-3
    sft_grad_w = 0.30
    rep_grad_w = 0.70
    long_every = 6  # ~16.7% organic 3.4-5.6KB curriculum steps

    np.random.seed(seed)
    mx.random.seed(seed)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    sft_ids, sft_msk, long_ids, long_msk, rep_ids, pool_stats = build_sft_v7_1_windows(
        tok, tr, seq_len=seq_len, n_short_windows=10000, n_long_windows=700, seed=71101
    )
    print(f"[{_ts()}] [SFT v7.1 Data] {pool_stats}")

    model, cfg = build_grown_dm6l_v2_50m(
        vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL, use_checkpoint=False
    )
    model.load_weights(str(BASE_91M_CKPT))
    master = to_fp32(model.trainable_parameters())
    model.set_dtype(mx.bfloat16)
    model.update(to_bf16(master))
    mx.eval(master, model.parameters())

    opt, opt_nm, _, _ = build_v2_multi_optimizer(
        cfg.vocab_size,
        peak_lr=peak_lr,
        adam_lr=adam_lr,
        total_steps=total_steps,
        warmup_steps=70,
        min_ratio=0.05,
        muon_wd=0.04,
        adam_wd=0.05,
    )
    opt.init(master)

    ssmax_sched = optim.join_schedules(
        [optim.linear_schedule(0.0, ssmax_lr, 70), optim.cosine_decay(ssmax_lr, total_steps - 70, ssmax_lr * 0.1)],
        [70],
    )
    opt_ssmax = optim.Adam(learning_rate=ssmax_sched)
    ssmax_params = {"g2": master["global_2"]["ssmax_s"], "g4": master["global_4"]["ssmax_s"]}
    opt_ssmax.init(ssmax_params)
    mx.eval(opt.state, opt_ssmax.state)

    vg_sft_short = nn.value_and_grad(model, lambda m, x, msk: compute_masked_sft_loss(m, x, msk, use_checkpoint=False))
    vg_sft_long = nn.value_and_grad(model, lambda m, x, msk: compute_masked_sft_loss(m, x, msk, use_checkpoint=True))
    vg_rep = nn.value_and_grad(model, lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, use_checkpoint=False)[:2])

    rng = np.random.default_rng(seed)
    s_perm = rng.permutation(len(sft_ids))
    l_perm = rng.permutation(len(long_ids))
    r_perm = rng.permutation(len(rep_ids))
    s_ptr = l_ptr = r_ptr = 0

    def _draw_indices(n_total: int, perm: np.ndarray, ptr: int, k: int) -> Tuple[np.ndarray, np.ndarray, int]:
        if ptr + k > len(perm):
            perm = rng.permutation(n_total)
            ptr = 0
        idx = perm[ptr : ptr + k]
        return idx, perm, ptr + k

    print(
        f"\n[{_ts()}] === MILESTONE 71C: SFT v7.1 (Diverse 8-Format Retrieval + Pointer-Chain Scratchpad + "
        f"30/70 SFT/Replay + Dedicated ssmax Adam {ssmax_lr} | {total_steps} steps) ==="
    )
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    ssmax_traj = [{"step": 0, "g2": _read_ssmax_means(master)[0], "g4": _read_ssmax_means(master)[1]}]
    live_code64 = 0.0

    for step in range(total_steps):
        use_long = (step > 0) and (step % long_every == 0)
        if use_long:
            idx_l, l_perm, l_ptr = _draw_indices(len(long_ids), l_perm, l_ptr, 2)
            xs = mx.array(long_ids[idx_l].astype(np.int32), dtype=mx.int32)
            ms = mx.array(long_msk[idx_l].astype(np.uint8), dtype=mx.uint8)
            (ls, ces), g_sft = vg_sft_long(model, xs, ms)
        else:
            idx_s, s_perm, s_ptr = _draw_indices(len(sft_ids), s_perm, s_ptr, 8)
            xs = mx.array(sft_ids[idx_s].astype(np.int32), dtype=mx.int32)
            ms = mx.array(sft_msk[idx_s].astype(np.uint8), dtype=mx.uint8)
            (ls, ces), g_sft = vg_sft_short(model, xs, ms)
        mx.eval(ls, ces, g_sft)

        idx_r, r_perm, r_ptr = _draw_indices(len(rep_ids), r_perm, r_ptr, 8)
        xr = mx.array(rep_ids[idx_r].astype(np.int32), dtype=mx.int32)
        (lr_l, bpb_r), g_rep = vg_rep(model, xr)
        mx.eval(lr_l, bpb_r, g_rep)

        if not (math.isfinite(float(ces.item())) and math.isfinite(float(bpb_r.item()))):
            raise RuntimeError(f"SFT v7.1 CIRCUIT-BREAKER at step {step}: non-finite loss")

        g_tot = tree_map(lambda a, b: sft_grad_w * a.astype(mx.float32) + rep_grad_w * b.astype(mx.float32), g_sft, g_rep)
        g_tot, gnorm = optim.clip_grad_norm(g_tot, 1.0)

        g_ssmax = {"g2": g_tot["global_2"]["ssmax_s"], "g4": g_tot["global_4"]["ssmax_s"]}
        g_main = _zero_ssmax_grads(g_tot)

        master = opt.apply_gradients(g_main, master)
        ssmax_params = opt_ssmax.apply_gradients(g_ssmax, {"g2": master["global_2"]["ssmax_s"], "g4": master["global_4"]["ssmax_s"]})
        master["global_2"]["ssmax_s"] = ssmax_params["g2"]
        master["global_4"]["ssmax_s"] = ssmax_params["g4"]
        model.update(to_bf16(master))
        mx.eval(master, model.state, opt.state, opt_ssmax.state, gnorm)

        if step == 0 or (step + 1) % 350 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            live_code64 = eval_shard_bpb_exact(model, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
            g2_s, g4_s = _read_ssmax_means(master)
            ssmax_traj.append({"step": step + 1, "g2": g2_s, "g4": g4_s})
            eta = (total_steps - (step + 1)) * (dt / (step + 1)) / 60.0
            print(
                f"  [{_ts()}] 91m_sftv7.1 step={step+1:4d}/{total_steps} | sft_ce={float(ces.item()):.3f} "
                f"rep_bpb={float(bpb_r.item()):.4f} | Code64={live_code64:.4f} | "
                f"ssmax=({g2_s:.3f},{g4_s:.3f}) | gnorm={float(gnorm.item()):.3f} | "
                f"RAM={mx.get_peak_memory()/1e9:.2f} GB | ETA={eta:.1f}m"
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_gb = round(mx.get_peak_memory() / 1e9, 2)
    model.update(master)
    mx.eval(model.parameters())
    model.save_weights(str(ckpt_path))
    meta = {
        "train_min": train_min,
        "peak_ram_gb": peak_gb,
        "live_code64": round(live_code64, 4),
        "pool_stats": pool_stats,
        "ssmax_traj": ssmax_traj,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    del model, master, opt, opt_nm, opt_ssmax
    gc.collect()
    mx.clear_cache()
    return ckpt_path, meta


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok, tr, ve, vc, bpt, vb_np, lens_np = load_1500mb_mc16k_data(Path("data/mix_1500mb"))
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    ckpt_v71, train_meta = train_sft_v7_1(tok, tr, vc, vb_np, lens_np, seq_len)

    m_v71, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=seq_len, vocab_size=tok.get_vocab_size(), engram_d_emb_head_total=GROW_D_TOTAL)
    m_v71.load_weights(str(ckpt_v71))
    m_v71.set_dtype(mx.bfloat16)
    mx.eval(m_v71.parameters())
    reload_c64 = eval_shard_bpb_exact(m_v71, vc, lens_mx, seq_len=seq_len, max_seqs=64, batch_size=8)
    parity_diff = abs(train_meta["live_code64"] - reload_c64)
    print(f"\n[SFT v7.1 PARITY] live_Code64={train_meta['live_code64']:.4f} vs reloaded={reload_c64:.4f} (diff={parity_diff:.5f})")

    ev_v71 = eval_model_rigorous("91M SFT v7.1", m_v71, tok, vc, ve, lens_mx, seq_len, run_full_public=True, run_demos=True)
    ev_v71["train_meta"] = train_meta
    ev_v71["parity_diff"] = round(parity_diff, 6)
    ev_v71["engram_wakeup"] = measure_engram_wakeup(ckpt_v71)
    del m_v71
    gc.collect()
    mx.clear_cache()

    m71b = json.loads(Path("runs/m71b_91m_sftv7/summary.json").read_text())
    all_res = {"91M_sftv7_1": ev_v71, "91M_sftv7": m71b["91M_sftv7"], "baselines": m71b["baselines"]}
    (OUT_DIR / "summary.json").write_text(json.dumps(all_res, indent=2))

    rows_pub = [
        "| Model | Code 2K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | 5-QA BN | ARC-C (BN) | OBQA (BN) | BoolQ-1k | **Untargeted 3-Avg** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_ret = [
        "| Model | Doc 8K (`n=64`) | Doc 16K (`n=64`, 95% CI) | Doc 32K (`n=64`, 95% CI) | DN 32K (`n=32`) | RULER MK-NIAH 4K / 8K / 16K / 32K | RULER VT-2Hop 4K / 8K / 16K |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ordered = [
        ("61M SFT v5", m71b["baselines"].get("61M_sftv5")),
        ("91M Base (M69)", m71b["baselines"].get("91M_base_m69")),
        ("91M SFT v6", m71b["baselines"].get("91M_sftv6")),
        ("91M SFT v7", m71b["91M_sftv7"]),
        ("**91M SFT v7.1**", ev_v71),
    ]
    for lbl, r in ordered:
        if not r:
            continue
        i, p, u = r["internal"], r["public"], r["untargeted"]
        rows_pub.append(
            f"| {lbl} | `{i['code_2k_full']:.4f}` | `{i['code_16k_512kb']:.4f}` | `{i['edu_2k_full']:.4f}` | "
            f"`{i['algo_id_1500m']:.1f}%` | `{p['wikitext103_bpb']:.4f}` | `{p['lambada_em']:.1f}%` | `{r['qa5_bn_avg']:.2f}%` | "
            f"`{u['arc_challenge']['acc_norm_pct']:.1f}%` | `{u['openbookqa']['acc_norm_pct']:.1f}%` | "
            f"`{u['boolq_1k']['acc_pct']:.1f}%` | **`{u['untargeted_3_avg']:.2f}%`** |"
        )
        dq, dn, mk, vt = r["doc_qa_n64"], r["distractor_needle_n32"], r["ruler_mk_niah_n32"], r["ruler_vt_2hop_n32"]
        rows_ret.append(
            f"| {lbl} | `{dq['8K']['em_pct']:.1f}%` | `{dq['16K']['em_pct']:.1f}%` ({dq['16K']['ci95_lo']}-{dq['16K']['ci95_hi']}) | "
            f"`{dq['32K']['em_pct']:.1f}%` ({dq['32K']['ci95_lo']}-{dq['32K']['ci95_hi']}) | `{dn['32K']['greedy_em_pct']:.1f}%` | "
            f"`{mk['4K']['em_pct']:.1f}%` / `{mk['8K']['em_pct']:.1f}%` / `{mk['16K']['em_pct']:.1f}%` / `{mk['32K']['em_pct']:.1f}%` | "
            f"`{vt['4K']['em_pct']:.1f}%` / `{vt['8K']['em_pct']:.1f}%` / `{vt['16K']['em_pct']:.1f}%` |"
        )

    lines = [
        "# Milestone 71C — Format-Generalizing `SFT v7.1` (8-Format Retrieval + Pointer Scratchpad + `30/70` Replay)",
        "",
        f"- **Training:** `{train_meta['train_min']} min` | Peak RAM `{train_meta['peak_ram_gb']} GB` | Parity diff `{parity_diff:.5f}`",
        f"- **Organic `ssmax_s` Trajectory:** `{json.dumps(train_meta['ssmax_traj'])}`",
        f"- **Cold 8K Static Decode (`SFT v7.1`):** `{json.dumps(ev_v71['decode_8k'])}`",
        "",
        "## 1. Retention, Targeted Public Suite, and Untargeted Benchmarks (`ARC-C`, `OBQA`, `BoolQ`)",
        "",
        *rows_pub,
        "",
        "## 2. High-Power Held-Out Retrieval (`n=64` DocQA) & Zero-Shot Disjoint `RULER-lite`",
        "",
        *rows_ret,
        "",
        "## 3. Unseen Qualitative Transcripts (`91M SFT v7.1`)",
        "",
    ]
    for k, v in (ev_v71["demos"] or {}).items():
        lines += [f"### `{k}`", v, ""]
    lines += [
        "### `32K_doc_qa_sample`", ev_v71["doc_qa_n64"]["32K"]["sample"], "",
        "### `32K_ruler_mk_niah_sample`", ev_v71["ruler_mk_niah_n32"]["32K"]["sample"], "",
        "### `16K_ruler_vt_2hop_sample`", ev_v71["ruler_vt_2hop_n32"]["16K"]["sample"], "",
    ]
    report = "\n".join(lines) + "\n"
    (OUT_DIR / "M71C_REPORT.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
