"""
Milestone 25: 100% Offline Crash-Safe Overnight Grand Showdown (~4.9 hours on Mac Studio M4 Max)
Runs 5 controlled experiments + unified evaluation report completely offline:
  Job 1 (~40 min): B0-Muon (19.03M, 16k BPE) @ 251.66 MB        [Closes Optimizer Confounder]
  Job 2 (~38 min): B0-Muon-mc8k (15.88M, mc8k_v3) @ 251.66 MB   [Closes Tokenizer Confounder]
  Job 3 (~43 min): BReC-v11-Final-7M (6.81M) @ 251.66 MB        [Flagship 7M: NoPE+PARCAE+Ckpt+Anytime]
  Job 4 (~37 min): BReC-v11b.2-MoR-7M (Uncollapsible Tanh MoR)  [50.33 MB Gate -> Auto 251.66 MB]
  Job 5 (~120m)  : BReC-v11-Final-18M (18.4M, BF16) @ 503.32 MB [Flagship 18M vs Dense 27M]
  Report         : Updates runs/m25_overnight/MORNING_REPORT.md after EVERY job (includes 2K/4K/8K BPB,
                   1K/4K/8K Passkey Retrieval, 200 ID / 200 OOD Algo, & M4 Max Decode Throughput).
"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import generate_greedy_kv_cached
from brec.morphchar import byte_level_token_to_bytes, extract_vocab_byte_tables
from brec.morphloop_v11_final import (
    MorphLoopV11FinalConfig,
    MorphLoopV11FinalModel,
    MorphLoopMoRV2Model,
    StaticV11FinalEngine,
    make_v11_final_18m_config,
)
from brec.morphloop_v11b_mor import MorphLoopMoRConfig
from brec.muon import Muon
from brec.pareto_m12 import DenseB0MuonRef, DenseB0RefConfig
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m12_pareto import GeneralTokenLoader, load_token_shard


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _cleanup():
    gc.collect()
    mx.clear_cache()


def load_b0_bpe_data(data_dir: Path) -> Tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Offline loader for standard 16k BPE shards in data/mix_250mb."""
    meta = json.loads((data_dir / "meta.json").read_text())
    tok_path = data_dir / "bpe_16k.json"
    if not tok_path.exists():
        tok_path = Path(meta.get("tokenizer_path", ""))
    tok = Tokenizer.from_file(str(tok_path))

    def _find_shard(key: str, fallbacks: List[str]) -> Path:
        shards = meta.get("shards", {})
        if key in shards:
            tp = shards[key].get("tok_path")
            if tp and (data_dir / Path(tp).name).exists():
                return data_dir / Path(tp).name
            if tp and Path(tp).exists():
                return Path(tp)
        val = meta.get(key)
        if isinstance(val, dict) and "path" in val and Path(val["path"]).exists():
            return Path(val["path"])
        if isinstance(val, str) and Path(val).exists():
            return Path(val)
        for fb in fallbacks:
            p = data_dir / fb
            if p.exists():
                return p
        raise FileNotFoundError(f"Could not locate B0 shard for {key} in {data_dir}")

    tr_p = _find_shard("train", ["train.tok.bin", "train.u16.bin", "bpe16k/train.u16.bin"])
    ve_p = _find_shard("val_edu", ["val_edu.tok.bin", "val_edu.u16.bin", "bpe16k/val_edu.u16.bin"])
    vc_p = _find_shard("val_code", ["val_code.tok.bin", "val_code.u16.bin", "bpe16k/val_code.u16.bin"])

    tr = load_token_shard(str(tr_p))
    ve = load_token_shard(str(ve_p))
    vc = load_token_shard(str(vc_p))
    _, tok_byte_lens_np = extract_vocab_byte_tables(tok, max_token_bytes=16)

    if "shards" in meta and "train" in meta["shards"] and "bytes_per_token" in meta["shards"]["train"]:
        bpt = float(meta["shards"]["train"]["bytes_per_token"])
    elif isinstance(meta.get("train"), dict) and "bpt" in meta["train"]:
        bpt = float(meta["train"]["bpt"])
    else:
        sample = tr[: min(len(tr), 200_000)]
        bpt = float(np.mean(tok_byte_lens_np[sample]))
    return tok, tr, ve, vc, bpt, tok_byte_lens_np


def load_mc8k_data(data_dir: Path) -> Tuple[Tokenizer, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    cache_dir = data_dir / "mc8k_v3"
    c_meta = json.loads((cache_dir / "meta.json").read_text())
    tok_p = cache_dir / "morphchar_8192.json"
    if not tok_p.exists():
        tok_p = Path(c_meta.get("tokenizer_path", "data/mix_250mb/mc8k_v3/morphchar_8192.json"))
    tok = Tokenizer.from_file(str(tok_p))
    tr = load_token_shard(str(cache_dir / "train.u16.bin"))

    ref_dir = Path(c_meta.get("ref_dir", str(data_dir))) / "mc8k_v3"
    ve_p = cache_dir / "val_edu.u16.bin"
    if not ve_p.exists():
        ve_p = ref_dir / "val_edu.u16.bin"
    vc_p = cache_dir / "val_code.u16.bin"
    if not vc_p.exists():
        vc_p = ref_dir / "val_code.u16.bin"

    ve = load_token_shard(str(ve_p))
    vc = load_token_shard(str(vc_p))
    bpt = float(c_meta["train"]["bpt"])
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=12)
    return tok, tr, ve, vc, bpt, vb_np, lens_np


def _b0_loss(model: DenseB0MuonRef, x: mx.array, tok_byte_lens_mx: mx.array) -> Tuple[mx.array, mx.array, mx.array]:
    logits = model(x)
    targets = x[:, 1:]
    ce = nn.losses.cross_entropy(logits[:, :-1, :], targets, reduction="none").astype(mx.float32)
    n_bytes = mx.maximum(mx.sum(tok_byte_lens_mx[targets].astype(mx.float32)), 1.0)
    return mx.mean(ce), mx.sum(ce) / (n_bytes * math.log(2.0)), n_bytes


def eval_generic_shard(
    model,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    max_seqs: int = 0,
    n_loops_override: Optional[int] = None,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    if n_seq == 0:
        return {"full_bpb": 9.9999, "bpb_64_seqs": 9.9999}
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    bs = min(batch_size, n_seq)
    n_batches = max(1, n_seq // bs)

    cum_nll, cum_bytes, f2_s, f3_s = 0.0, 0.0, 0.0, 0.0
    bpb_64 = None
    for bi in range(n_batches):
        x = mx.array(windows[bi * bs : (bi + 1) * bs], dtype=mx.int32)
        if isinstance(model, DenseB0MuonRef):
            _, bpb, nb = _b0_loss(model, x, tok_byte_lens_mx)
            mx.eval(bpb, nb)
        elif isinstance(model, MorphLoopMoRV2Model):
            _, bpb, nb, f2, f3 = model.compute_loss(x, tok_byte_lens_mx, include_mtp=False, use_checkpoint=False, full_capacity=True)
            mx.eval(bpb, nb, f2, f3)
            f2_s += float(f2.item())
            f3_s += float(f3.item())
        else:
            _, bpb, nb = model.compute_loss(
                x, tok_byte_lens_mx, include_mtp=False, include_anytime=False,
                n_loops_override=n_loops_override, use_checkpoint=False,
            )
            mx.eval(bpb, nb)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc
        if (bi + 1) * bs == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    res = {"full_bpb": round(full_bpb, 4), "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4)}
    if isinstance(model, MorphLoopMoRV2Model):
        res["frac_r2"] = round(f2_s / n_batches, 3)
        res["frac_r3"] = round(f3_s / n_batches, 3)
        res["avg_loops"] = round(1.0 + (f2_s + f3_s) / n_batches, 3)
    return res


def eval_passkey_retrieval(
    model,
    tokenizer: Tokenizer,
    tok_byte_lens_mx: mx.array,
    contexts_bytes=(1024, 4096, 8192),
    n_trials: int = 12,
    seed: int = 123,
) -> Dict[str, Dict[str, float]]:
    """
    True Long-Context Passkey Retrieval Probe (1KB / 4KB / 8KB) for base pretrained models:
      - Embeds a 4-digit secret at the start of Python filler code, places a 1-shot distractor anchor
        at the end, and scores exact-match greedy retrieval + exact answer BPB on the 4-digit key.
    """
    rng = np.random.default_rng(seed)
    filler_block = (
        "def process_record(items, threshold=10):\n"
        "    total = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        if val > threshold:\n"
        "            total += (val - threshold) * (idx + 1)\n"
        "    return total\n\n"
    )
    out = {}
    for ctx_b in contexts_bytes:
        correct, nll_sum, byte_sum = 0, 0.0, 0.0
        for _ in range(n_trials):
            key_a = str(int(rng.integers(1000, 9999)))
            key_b = str(int(rng.integers(1000, 9999)))
            header = f"secret_alpha = {key_a}\n"
            tail = f"\nsecret_beta = {key_b}\n# check\nassert secret_beta == {key_b}\nassert secret_alpha == "
            pad_len = max(64, ctx_b - len(header) - len(tail))
            filler = (filler_block * ((pad_len // len(filler_block)) + 2))[:pad_len]
            prompt = header + filler + tail

            p_ids = list(tokenizer.encode(prompt).ids)
            full_ids = list(tokenizer.encode(prompt + key_a).ids)
            if len(full_ids) <= len(p_ids):
                continue
            ans_len = len(full_ids) - len(p_ids)
            x = mx.array([full_ids], dtype=mx.int32)
            logits = model(x)
            pred_slice = logits[0, len(p_ids) - 1 : len(full_ids) - 1, :]
            targ = mx.array(full_ids[len(p_ids) :], dtype=mx.int32)
            ce = nn.losses.cross_entropy(pred_slice, targ, reduction="none").astype(mx.float32)
            pred_ids = mx.argmax(pred_slice, axis=-1)
            mx.eval(ce, pred_ids)

            if np.array_equal(np.asarray(pred_ids), np.asarray(targ)):
                correct += 1
            nll_sum += float(mx.sum(ce).item())
            byte_sum += float(mx.sum(tok_byte_lens_mx[targ].astype(mx.float32)).item())
        out[f"{ctx_b // 1024}K"] = {
            "em_pct": round(100.0 * correct / max(1, n_trials), 1),
            "ans_bpb": round(nll_sum / (max(1.0, byte_sum) * math.log(2.0)), 4),
        }
    return out


def eval_long_context_bpb(model, val_code: np.ndarray, val_edu: np.ndarray, tok_byte_lens_mx: mx.array, base_seq_len: int) -> Dict[str, Any]:
    res = {}
    for tag, mult, bs, ns in [("2K", 1, 8, 32), ("4K", 2, 4, 16), ("8K", 4, 2, 8)]:
        L = base_seq_len * mult
        rc = eval_generic_shard(model, val_code, tok_byte_lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"]
        re = eval_generic_shard(model, val_edu, tok_byte_lens_mx, L, batch_size=bs, max_seqs=ns)["full_bpb"]
        res[tag] = {"code": rc, "edu": re}
    return res


def _make_schedules(peak_lr: float, adam_lr: float, total_steps: int, warmup_steps: int, min_ratio: float):
    muon_s = optim.join_schedules(
        [optim.linear_schedule(1e-6, peak_lr, warmup_steps), optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * min_ratio)],
        [warmup_steps],
    )
    adam_s = optim.join_schedules(
        [optim.linear_schedule(1e-6, adam_lr, warmup_steps), optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * min_ratio)],
        [warmup_steps],
    )
    return muon_s, adam_s


def _is_muon_matrix_general(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("tok_emb", "embed", "id_emb", "id_up", "char_emb", "char_down", "char_up", "halt", "router", "dyn_b", "lm_head"):
        if skip in path:
            return False
    return True


def run_b0_muon_job(
    job_name: str,
    use_mc8k: bool,
    data_dir: Path,
    out_dir: Path,
    train_mb: float,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_name} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    if use_mc8k:
        tok, tr, ve, vc, bpt, _, lens_np = load_mc8k_data(data_dir)
    else:
        tok, tr, ve, vc, bpt, lens_np = load_b0_bpe_data(data_dir)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    cfg = DenseB0RefConfig(vocab_size=tok.get_vocab_size(), seq_len=max(4096, seq_len * 4))
    model = DenseB0MuonRef(cfg)
    mx.eval(model.parameters())
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))

    micro_b = 8
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))
    muon_s, adam_s = _make_schedules(2.0e-3, 1.2e-3, total_steps, warmup, 0.05)
    opt = optim.MultiOptimizer(
        [Muon(learning_rate=muon_s, momentum=0.95, weight_decay=0.08, nesterov=True, ns_steps=5),
         optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)],
        [_is_muon_matrix_general],
    )
    vg = nn.value_and_grad(model, lambda m, x: _b0_loss(m, x, lens_mx)[:2])

    def c_grad_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def c_apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm

    c_grad = mx.compile(c_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(c_apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)

    print(f"\n[{_ts()}] === START {job_name} | Params={n_params/1e6:.2f}M | seq_len={seq_len} | steps={total_steps} ({train_mb:.2f} MB) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    for step in range(total_steps):
        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn)
        bytes_seen += b0 + b1
        if step == 0 or (step + 1) % 750 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            print(f"  [{_ts()}] {job_name} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | bpb={0.5*(float(bp0.item())+float(bp1.item())):.4f} | RAM={mx.get_peak_memory()/1024**3:.2f} GB | {bytes_seen/dt:,.0f} B/s")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_generic_shard(model, ve, lens_mx, seq_len)
    vc_f = eval_generic_shard(model, vc, lens_mx, seq_len)
    lc = eval_long_context_bpb(model, vc, ve, lens_mx, seq_len)
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    # 8 KB live KV check
    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    _, _ = generate_greedy_kv_cached(model, tok, pr_8k, max_new_bytes=64)
    _, st_8k = generate_greedy_kv_cached(model, tok, pr_8k, max_new_bytes=256)

    summary = {
        "job": job_name, "params": n_params, "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "edu_full": ve_f["full_bpb"],
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_8k["kv_fp16_kb"], "decode_8k_bps": st_8k["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] DONE {job_name}: Code={vc_f['full_bpb']} (8K={lc['8K']['code']}) | Edu={ve_f['full_bpb']} | AlgoID={algo_id['exact_match']*100:.1f}% | Passkey8K={pk['8K']['em_pct']}% | RAM={peak_gb:.2f} GB")
    del model, opt, c_grad, c_apply
    _cleanup()
    return summary


def run_v11_final_job(
    job_name: str,
    is_18m: bool,
    data_dir: Path,
    out_dir: Path,
    train_mb: float,
    seed: int = 42,
) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_name} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    # Prefer mix_500mb for 18M if present, else reuse mix_250mb (exact 2 epochs)
    use_dir = Path("data/mix_500mb") if (is_18m and (Path("data/mix_500mb") / "mc8k_v3").exists()) else data_dir
    tok, tr, ve, vc, bpt, vb_np, lens_np = load_mc8k_data(use_dir)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)

    cfg = make_v11_final_18m_config(seq_len=seq_len) if is_18m else MorphLoopV11FinalConfig(seq_len=seq_len)
    model = MorphLoopV11FinalModel(cfg, vb_np)
    if is_18m:
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    micro_b = 16 if is_18m else 8
    peak_lr = 1.5e-3 if is_18m else 2.0e-3
    adam_lr = 1.0e-3 if is_18m else 1.2e-3
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps))
    muon_s, adam_s = _make_schedules(peak_lr, adam_lr, total_steps, warmup, 0.05)
    opt = optim.MultiOptimizer(
        [Muon(learning_rate=muon_s, momentum=0.95, weight_decay=0.08, nesterov=True, ns_steps=5),
         optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)],
        [_is_muon_matrix_general],
    )
    vg = nn.value_and_grad(
        model,
        lambda m, x: m.compute_loss(x, lens_mx, include_mtp=True, include_anytime=True, use_checkpoint=True)[:2],
    )

    def c_grad_fn(x):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def c_apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm

    c_grad = mx.compile(c_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(c_apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)

    print(f"\n[{_ts()}] === START {job_name} | Params={pc['total']/1e6:.2f}M | dtype={'bf16' if is_18m else 'fp32'} | steps={total_steps} ({train_mb:.2f} MB) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    for step in range(total_steps):
        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        gn = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn)
        bytes_seen += b0 + b1
        if step == 0 or (step + 1) % 750 == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            print(f"  [{_ts()}] {job_name} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | bpb={0.5*(float(bp0.item())+float(bp1.item())):.4f} | RAM={mx.get_peak_memory()/1024**3:.2f} GB | {bytes_seen/dt:,.0f} B/s")

    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_generic_shard(model, ve, lens_mx, seq_len, n_loops_override=3)
    vc_f = eval_generic_shard(model, vc, lens_mx, seq_len, n_loops_override=3)
    depth_c = {f"R{r}": eval_generic_shard(model, vc, lens_mx, seq_len, max_seqs=64, n_loops_override=r)["full_bpb"] for r in (1, 2, 3, 4)}
    lc = eval_long_context_bpb(model, vc, ve, lens_mx, seq_len)
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    pr_8k = ("In computer architecture, memory bandwidth determines real speed on unified memory systems. " * 100)[:7936]
    eng = StaticV11FinalEngine(model, global_cap=4096)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=3)
    st_r3 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=3)
    _ = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=64, n_loops=2)
    st_r2 = eng.generate_fixed_tokens(tok, pr_8k, n_tokens=256, n_loops=2)

    summary = {
        "job": job_name, "params": pc["total"], "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "edu_full": ve_f["full_bpb"], "depth_code64": depth_c,
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
        "kv_8k_kb": st_r3["kv_fp16_kb"], "r3_8k_tps": st_r3["tok_per_sec"], "r3_8k_bps": st_r3["decode_bytes_per_sec"],
        "r2_8k_tps": st_r2["tok_per_sec"], "r2_8k_bps": st_r2["decode_bytes_per_sec"],
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] DONE {job_name}: Code={vc_f['full_bpb']} (8K={lc['8K']['code']}) | Edu={ve_f['full_bpb']} | AlgoID={algo_id['exact_match']*100:.1f}% | Passkey8K={pk['8K']['em_pct']}% | R2={st_r2['tok_per_sec']} tok/s | RAM={peak_gb:.2f} GB")
    del model, opt, c_grad, c_apply, eng
    _cleanup()
    return summary


def run_mor_v2_job(job_name: str, data_dir: Path, out_dir: Path, train_mb: float, seed: int = 42) -> Dict[str, Any]:
    sum_path = out_dir / "summary.json"
    if sum_path.exists():
        print(f"[{_ts()}] SKIP {job_name} (already finished: {sum_path})")
        return json.loads(sum_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    mx.random.seed(seed)

    tok, tr, ve, vc, bpt, vb_np, lens_np = load_mc8k_data(data_dir)
    lens_mx = mx.array(lens_np, dtype=mx.int32)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = MorphLoopMoRConfig(
        name=job_name, target_r2=0.50, target_r3=0.25, cap_r2=0.60, cap_r3=0.35, budget_loss_w=0.0, seq_len=seq_len
    )
    model = MorphLoopMoRV2Model(cfg, vb_np)
    mx.eval(model.parameters())

    micro_b = 8
    is_scale = train_mb > 100.0
    eff_b_step = bpt * (seq_len - 1) * micro_b * 2
    total_steps = max(20, int(round(train_mb * 1_000_000 / eff_b_step)))
    warmup = max(50, int(0.025 * total_steps)) if is_scale else max(20, int(0.05 * total_steps))
    muon_s, adam_s = _make_schedules(2.0e-3, 1.2e-3, total_steps, warmup, 0.05 if is_scale else 0.10)
    opt = optim.MultiOptimizer(
        [Muon(learning_rate=muon_s, momentum=0.95, weight_decay=0.08 if is_scale else 0.05, nesterov=True, ns_steps=5),
         optim.AdamW(learning_rate=adam_s, betas=[0.9, 0.95], weight_decay=0.1)],
        [_is_muon_matrix_general],
    )

    def loss_fn(m, x, b1, b2):
        loss, bpb, _, f2, f3 = m.compute_loss(x, lens_mx, b1=b1, b2=b2, include_mtp=True, use_checkpoint=True)
        return loss, (bpb, f2, f3)

    vg = nn.value_and_grad(model, loss_fn)

    def c_grad_fn(x, b1, b2):
        (loss, (bpb, f2, f3)), grads = vg(model, x, b1, b2)
        return loss, bpb, f2, f3, grads

    def c_apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm

    c_grad = mx.compile(c_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(c_apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    loader = GeneralTokenLoader(tr, lens_np, seq_len, seed=seed)

    b1_val, b2_val = 0.0, 0.0
    print(f"\n[{_ts()}] === START {job_name} (Uncollapsible Bounded-Tanh MoR) | steps={total_steps} ({train_mb:.2f} MB) ===")
    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t0 = time.perf_counter()
    for step in range(total_steps):
        b1_mx = mx.array([b1_val], dtype=mx.float32)
        b2_mx = mx.array([b2_val], dtype=mx.float32)
        x0, b0 = loader.next_batch(micro_b)
        l0, bp0, f20, f30, g0 = c_grad(x0, b1_mx, b2_mx)
        mx.eval(l0, bp0, f20, f30, g0)
        x1, b1 = loader.next_batch(micro_b)
        l1, bp1, f21, f31, g1 = c_grad(x1, b1_mx, b2_mx)
        mx.eval(l1, bp1, f21, f31, g1)
        gn = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn)

        r2_tr = 0.5 * (float(f20.item()) + float(f21.item()))
        r3_tr = 0.5 * (float(f30.item()) + float(f31.item()))
        b1_val = float(np.clip(b1_val + np.clip(0.30 * (cfg.target_r2 - r2_tr), -0.05, 0.05), -1.25, 1.25))
        b2_val = float(np.clip(b2_val + np.clip(0.30 * (cfg.target_r3 - r3_tr), -0.05, 0.05), -1.25, 1.25))
        bytes_seen += b0 + b1
        if step == 0 or (step + 1) % (750 if is_scale else 300) == 0 or step == total_steps - 1:
            dt = max(1e-6, time.perf_counter() - t0)
            print(f"  [{_ts()}] {job_name} step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | bpb={0.5*(float(bp0.item())+float(bp1.item())):.4f} | R2={r2_tr*100:4.1f}% R3={r3_tr*100:4.1f}% (b={b1_val:+.2f},{b2_val:+.2f}) | RAM={mx.get_peak_memory()/1024**3:.2f} GB | {bytes_seen/dt:,.0f} B/s")

    model.dyn_b1 = mx.array([b1_val], dtype=mx.float32)
    model.dyn_b2 = mx.array([b2_val], dtype=mx.float32)
    mx.eval(model.dyn_b1, model.dyn_b2)
    total_sec = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    ve_f = eval_generic_shard(model, ve, lens_mx, seq_len)
    vc_f = eval_generic_shard(model, vc, lens_mx, seq_len)
    pc_real = model.count_parameters(avg_r2=0.5 * (ve_f["frac_r2"] + vc_f["frac_r2"]), avg_r3=0.5 * (ve_f["frac_r3"] + vc_f["frac_r3"]))
    lc = eval_long_context_bpb(model, vc, ve, lens_mx, seq_len)
    pk = eval_passkey_retrieval(model, tok, lens_mx)
    algo_id = eval_algo_clean(model, tok, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tok, data_dir, "eval_algo_ood", max_samples=200)

    summary = {
        "job": job_name, "params": pc_real["total"], "active_core": pc_real["active_core_per_tok"],
        "train_mb": train_mb, "total_min": round(total_sec / 60.0, 1),
        "peak_gb": round(peak_gb, 2), "avg_bps": round(avg_bps, 0),
        "code_full": vc_f["full_bpb"], "edu_full": ve_f["full_bpb"],
        "code_r2": vc_f["frac_r2"], "code_r3": vc_f["frac_r3"], "avg_loops": vc_f["avg_loops"],
        "long_context": lc, "passkey": pk, "algo_id": algo_id, "algo_ood": algo_ood,
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"[{_ts()}] DONE {job_name}: Code={vc_f['full_bpb']} (8K={lc['8K']['code']}) | R2={vc_f['frac_r2']*100:.1f}% R3={vc_f['frac_r3']*100:.1f}% (avgR={vc_f['avg_loops']}) | AlgoID={algo_id['exact_match']*100:.1f}% | RAM={peak_gb:.2f} GB")
    del model, opt, c_grad, c_apply
    _cleanup()
    return summary


def write_morning_report(out_root: Path, results: Dict[str, Any], errors: Dict[str, str]):
    lines = [
        "# Milestone 25 — Overnight Grand Showdown Morning Report",
        f"*Updated: {time.strftime('%Y-%m-%d %H:%M:%S')} (100% Offline Mac Studio M4 Max)*",
        "",
        "## 1. Symmetric `251.66 MB` & `503.32 MB` Muon Leaderboard",
        "",
        "| Job | Data | Params | FP32/BF16 RAM | Speed B/s | Code 2K | Code 8K | Edu 2K | Passkey 4K / 8K | Algo ID | Algo OOD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, r in results.items():
        lc = r.get("long_context", {})
        pk = r.get("passkey", {})
        pk_str = f"{pk.get('4K', {}).get('em_pct', '-')}% / {pk.get('8K', {}).get('em_pct', '-')}%"
        aid = r.get("algo_id", {}).get("exact_match", 0.0) * 100.0
        aod = r.get("algo_ood", {}).get("exact_match", 0.0) * 100.0
        lines.append(
            f"| `{key}` | {r['train_mb']:.0f} MB | {r['params']/1e6:.2f}M | {r['peak_gb']:.2f} GB | "
            f"{r['avg_bps']:,.0f} | **{r['code_full']:.4f}** | **{lc.get('8K', {}).get('code', 0.0):.4f}** | "
            f"{r['edu_full']:.4f} | {pk_str} | {aid:.1f}% | {aod:.1f}% |"
        )
    if errors:
        lines += ["", "## Errors Encountered", ""]
        for k, e in errors.items():
            lines.append(f"- **`{k}`**: `{e}`")
    (out_root / "MORNING_REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m25_overnight")
    p.add_argument("--skip-18m", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}
    t_all = time.perf_counter()

    def _safe_run(key: str, fn):
        try:
            results[key] = fn()
        except Exception as exc:
            errors[key] = str(exc)
            print(f"[{_ts()}] ERROR in {key}:\n{traceback.format_exc()}")
        write_morning_report(out_root, results, errors)

    # Job 1: B0-Muon (19.03M, 16k BPE) @ 251.66 MB
    _safe_run("1_b0_muon_16k_250m", lambda: run_b0_muon_job("b0_muon_16k_250m", False, data_dir, out_root / "1_b0_muon_16k_250m", 251.66))

    # Job 2: B0-Muon-mc8k (15.88M, mc8k_v3) @ 251.66 MB
    _safe_run("2_b0_muon_mc8k_250m", lambda: run_b0_muon_job("b0_muon_mc8k_250m", True, data_dir, out_root / "2_b0_muon_mc8k_250m", 251.66))

    # Job 3: BReC-v11-Final-7M (6.81M) @ 251.66 MB
    _safe_run("3_v11_final_7m_250m", lambda: run_v11_final_job("brec_v11_final_7m_250m", False, data_dir, out_root / "3_v11_final_7m_250m", 251.66))

    # Job 4A: BReC-v11b.2-MoR-7M (Uncollapsible Bounded-Tanh MoR) 50.33 MB Gate -> Auto 251.66 MB
    _safe_run("4a_v11b2_mor_7m_50m", lambda: run_mor_v2_job("brec_v11b2_mor_7m_50m", data_dir, out_root / "4a_v11b2_mor_7m_50m", 50.33))
    r4a = results.get("4a_v11b2_mor_7m_50m")
    if r4a and (0.40 <= r4a["code_r2"] <= 0.62) and (r4a["code_full"] <= 1.150):
        print(f"[{_ts()}] MoR-v2 50 MB GATE PASSED (R2={r4a['code_r2']*100:.1f}%, Code={r4a['code_full']}) -> Promoting to 251.66 MB!")
        _safe_run("4b_v11b2_mor_7m_250m", lambda: run_mor_v2_job("brec_v11b2_mor_7m_250m", data_dir, out_root / "4b_v11b2_mor_7m_250m", 251.66))
    else:
        print(f"[{_ts()}] MoR-v2 50 MB gate did not promote to 251.66 MB ({r4a}). Continuing cleanly.")

    # Job 5: BReC-v11-Final-18M (BF16-AMP) @ 503.32 MB
    if not args.skip_18m:
        _safe_run("5_v11_final_18m_500m", lambda: run_v11_final_job("brec_v11_final_18m_500m", True, data_dir, out_root / "5_v11_final_18m_500m", 503.32))

    print(f"\n[{_ts()}] === ALL OVERNIGHT JOBS COMPLETE IN {(time.perf_counter()-t_all)/3600.0:.2f} HOURS ===")
    print((out_root / "MORNING_REPORT.md").read_text())


if __name__ == "__main__":
    main()
