"""
Milestone 9: BReC-v6 (Hourglass-MorphChar-13M) Exact 50.33 MB Controlled Race on M4 Max.
  - Reuses cached data/mix_250mb/mc8k_v2/ immediately (zero tokenizer wait).
  - Exact B=8 x 2 FP32 micro-batch parity with B0; calibrated via exact global BPT to hit 50.33 MB.
  - 3,680 layer-token steps per 2 KB (-31.5% vs B0's 5,376, -42.5% vs V5-2's 6,400!).
  - Full 4.19 MB exact-byte eval + X-Ray (0_CORE, 0_CHAR, 0_EID) + 200 ID / 200 OOD Algo + 1-pass spec stats.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Dict, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.eval import TASK_NAMES
from brec.hourglass import HourglassConfig, HourglassMorphCharModel
from brec.morphchar import (
    MORPHCHAR_V2_PATTERN,
    build_morphchar_tokenizer,
    extract_vocab_byte_tables,
)
from scripts.run_m8_morphchar import FastTokenLoader, encode_file_to_u16


def eval_full_shard(
    model: HourglassMorphCharModel,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    zero_char: bool = False,
    zero_eid: bool = False,
    zero_core: bool = False,
    max_seqs: int = 0,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    n_batches = n_seq // batch_size

    cum_nll = 0.0
    cum_bytes = 0.0
    bpb_64 = None
    t0 = time.perf_counter()

    for bi in range(n_batches):
        x = mx.array(windows[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        _, bpb, nb = model.compute_loss(
            x,
            tok_byte_lens_mx,
            include_mtp=False,
            zero_char=zero_char,
            zero_eid=zero_eid,
            zero_core=zero_core,
        )
        mx.eval(bpb, nb)
        b_cnt = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * b_cnt
        cum_bytes += b_cnt
        if (bi + 1) * batch_size == 64:
            bpb_64 = cum_nll / (cum_bytes * math.log(2.0))

    dt = max(1e-6, time.perf_counter() - t0)
    full_bpb = cum_nll / (max(1.0, cum_bytes) * math.log(2.0))
    return {
        "full_bpb": round(full_bpb, 4),
        "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4),
        "bytes_eval": float(cum_bytes),
        "exact_bpt": round(cum_bytes / max(1.0, n_batches * batch_size * (seq_len - 1)), 4),
        "eval_bps": round(cum_bytes / dt, 0),
    }


def eval_algo(
    model: HourglassMorphCharModel,
    tokenizer: Tokenizer,
    data_dir: Path,
    split_name: str,
    max_samples: int = 200,
) -> Dict[str, object]:
    pairs = json.loads((data_dir / f"{split_name}.json").read_text())[:max_samples]
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)

    correct = 0
    prefix_aligned = 0
    per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}
    total_nll = 0.0
    total_ans_bytes = 0

    for item in pairs:
        prompt = item["prompt"]
        ans = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        per_task[t_name]["total"] += 1

        pred, _ = model.generate(prompt, tokenizer, max_new_bytes=16, temperature=0.0, stop_char="\n")
        if pred.strip() == ans:
            correct += 1
            per_task[t_name]["correct"] += 1

        p_ids = tokenizer.encode("\n" + prompt).ids[-model.cfg.seq_len :]
        f_ids = tokenizer.encode("\n" + prompt + ans + "\n").ids[-model.cfg.seq_len :]
        if f_ids[: len(p_ids)] == p_ids:
            prefix_aligned += 1
            x = mx.array(f_ids, dtype=mx.int32)[None, :]
            logits = model(x, e_eff=e_eff)
            ce = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="none")[0]
            ans_nll = mx.sum(ce[len(p_ids) - 1 :])
            mx.eval(ans_nll)
            total_nll += float(ans_nll.item())
        else:
            def _nll(ids_l):
                x = mx.array(ids_l, dtype=mx.int32)[None, :]
                v = nn.losses.cross_entropy(model(x, e_eff=e_eff)[:, :-1, :], x[:, 1:], reduction="sum")
                mx.eval(v)
                return float(v.item())
            total_nll += max(0.0, _nll(f_ids) - _nll(p_ids))
        total_ans_bytes += len((ans + "\n").encode("utf-8"))

    n = max(1, len(pairs))
    return {
        "exact_match": round(correct / n, 4),
        "answer_bpb": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
        "prefix_aligned_frac": round(prefix_aligned / n, 4),
        "correct": correct,
        "total": len(pairs),
        "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
    }


def build_hourglass_trainer(
    model: HourglassMorphCharModel,
    tok_byte_lens_mx: mx.array,
    peak_lr: float,
    total_steps: int,
    warmup_steps: int,
):
    sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(m, x):
        loss, bpb, _ = m.compute_loss(x, tok_byte_lens_mx, include_mtp=True)
        return loss, bpb

    vg = nn.value_and_grad(model, loss_fn)

    def micro_grad_fn(x: mx.array):
        (loss, bpb), grads = vg(model, x)
        return loss, bpb, grads

    def apply_two_grads(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m9_v6_hourglass_13m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())

    cfg = HourglassConfig()
    cache_dir = data_dir / cfg.tokenizer_tag
    tok_path = cache_dir / f"morphchar_{cfg.vocab_size}.json"
    cache_meta_path = cache_dir / "meta.json"

    if tok_path.exists() and cache_meta_path.exists():
        tokenizer = Tokenizer.from_file(str(tok_path))
        c_meta = json.loads(cache_meta_path.read_text())
        print(f"Loaded cached {cfg.tokenizer_tag} tokenizer & shards from {cache_dir}")
    else:
        t_tok = time.perf_counter()
        print(f"Building {cfg.tokenizer_tag} ({cfg.vocab_size}) tokenizer strictly on train.bin...")
        tokenizer = build_morphchar_tokenizer(
            meta["shards"]["train"]["byte_path"],
            tok_path,
            vocab_size=cfg.vocab_size,
            sample_mb=64.0,
            pattern=MORPHCHAR_V2_PATTERN,
        )
        c_meta = {}
        for sh_name in ("train", "val_edu", "val_code"):
            c_meta[sh_name] = encode_file_to_u16(
                meta["shards"][sh_name]["byte_path"], cache_dir / f"{sh_name}.u16.bin", tokenizer
            )
        cache_meta_path.write_text(json.dumps(c_meta, indent=2))
        print(f"  Built & encoded in {time.perf_counter()-t_tok:.1f}s")

    # Even seq_len calibrated to ~2,048 bytes (multiple of 64)
    cfg.seq_len = int(round((2048.0 / c_meta["train"]["bpt"]) / 64.0) * 64)
    vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)

    model = HourglassMorphCharModel(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()
    layer_tok_steps = cfg.n_enc_layers * cfg.seq_len + cfg.n_core_layers * (cfg.seq_len // 2) + cfg.n_dec_layers * cfg.seq_len

    print("====================================================================================")
    print(
        f"MILESTONE 9: BReC-v6 ({cfg.name}) | Total={pc['total']/1e6:.2f}M "
        f"(CharHead8k={pc['char_head']/1e6:.2f}M | Outer2L={pc['outer']/1e6:.2f}M | "
        f"Bridge={pc['bridge']/1e6:.2f}M | Core6L@M={cfg.seq_len//2}:{pc['core']/1e6:.2f}M | MTP1={pc['mtp']/1e6:.2f}M)"
    )
    print(f"  seq_len={cfg.seq_len} (Core M={cfg.seq_len//2}) | layer-token steps={layer_tok_steps} vs B0's 5,376 ({100*(layer_tok_steps/5376 - 1):+.1f}%)")
    print("====================================================================================")

    val_edu_arr = np.fromfile(str(cache_dir / "val_edu.u16.bin"), dtype=np.uint16)
    val_code_arr = np.fromfile(str(cache_dir / "val_code.u16.bin"), dtype=np.uint16)

    # Exact global-BPT step calibration (hits 50.33 MB cleanly!)
    exact_b_per_seq = c_meta["train"]["bpt"] * (cfg.seq_len - 1)
    eff_bytes_per_step = exact_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = FastTokenLoader(cache_dir / "train.u16.bin", tok_byte_lens_np, cfg.seq_len, seed=args.seed)
    print(
        f"  Exact global BPT={c_meta['train']['bpt']:.4f} => {exact_b_per_seq:.0f} B/seq | "
        f"eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 exact parity) | "
        f"target={target_bytes/1e6:.2f} MB => {total_steps} steps (warmup={warmup_steps})"
    )

    opt, c_grad, c_apply = build_hourglass_trainer(model, tok_byte_lens_mx, args.peak_lr, total_steps, warmup_steps)

    mx.clear_cache()
    mx.reset_peak_memory()
    bytes_seen = 0
    t_start = time.perf_counter()
    t_load_acc = 0.0
    t_grad_acc = 0.0
    t_apply_acc = 0.0
    eval_points = {max(1, total_steps // 2 - 1), total_steps - 1}
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for step in range(total_steps):
        tl0 = time.perf_counter()
        x0, b0 = loader.next_batch(args.micro_batch)
        tl1 = time.perf_counter()
        l0, bp0, g0 = c_grad(x0)
        mx.eval(l0, bp0, g0)
        tg1 = time.perf_counter()

        x1, b1 = loader.next_batch(args.micro_batch)
        tl2 = time.perf_counter()
        l1, bp1, g1 = c_grad(x1)
        mx.eval(l1, bp1, g1)
        tg2 = time.perf_counter()

        gnorm, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gnorm, cur_lr)
        ta2 = time.perf_counter()

        if step > 0:
            t_load_acc += (tl1 - tl0) + (tl2 - tg1)
            t_grad_acc += (tg1 - tl1) + (tg2 - tl2)
            t_apply_acc += ta2 - tg2
        bytes_seen += b0 + b1

        if step == 20:
            print(
                f"  [PROFILE steps 1..20] loader={1000*t_load_acc/20.0:.2f}ms | "
                f"2x_c_grad={1000*t_grad_acc/20.0:.1f}ms | c_apply={1000*t_apply_acc/20.0:.1f}ms"
            )

        if step == 0 or (step + 1) % 150 == 0 or step in eval_points:
            dt = max(1e-6, time.perf_counter() - t_start)
            bps = bytes_seen / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            tr_bpb_val = 0.5 * (float(bp0.item()) + float(bp1.item()))
            rec = {
                "step": step,
                "bytes_seen": bytes_seen,
                "lr": round(float(cur_lr.item()), 6),
                "train_bpb": round(tr_bpb_val, 4),
                "char_alpha": round(float(model.char_alpha.item()), 4),
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                if step == total_steps - 1:
                    ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
                    vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_edu_64"] = ve["bpb_64_seqs"]
                    rec["val_code_full"] = vc["full_bpb"]
                    rec["val_code_64"] = vc["bpb_64_seqs"]
                else:
                    ve = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=64)
                    vc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, max_seqs=64)
                    rec["val_edu_64"] = ve["full_bpb"]
                    rec["val_code_64"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"alpha={rec['char_alpha']:.3f} | RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | alpha={rec['char_alpha']:.3f} | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n====================================================================================")
    print("FINAL FULL-SHARD 4.19 MB EXACT-BYTE EVAL + X-RAY (0_CORE/0_CHAR/0_EID) + ALGO + DEMOS")
    print("====================================================================================")
    ve_final = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    vc_final = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)

    ve_zcore = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_core=True, max_seqs=64)
    vc_zcore = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_core=True, max_seqs=64)
    ve_zc = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    vc_zc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    ve_ze = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
    vc_ze = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)

    print(f"  Learned char_alpha={float(model.char_alpha.item()):.4f}")
    print(
        f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} "
        f"| 0_CORE={ve_zcore['full_bpb']:.4f} | 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f}"
    )
    print(
        f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} "
        f"| 0_CORE={vc_zcore['full_bpb']:.4f} | 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f}"
    )

    algo_id = eval_algo(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that "),
        ("english_2", "In modern computer architecture, memory bandwidth "),
        ("python", "def fibonacci(n):\n    if "),
        ("python_2", "def binary_search(arr, target):\n    left, right = "),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + 1-Pass Lossless Speculative B/pass:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, _ = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.7, top_p=0.9, use_speculative=False)
        _, spec_st = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.0, use_speculative=True)
        demos[tag] = {"text": txt, "spec_stats": spec_st}
        print(f"    [{tag:9s} | spec={spec_st['bytes_per_pass']:.2f} B/pass]: {txt.replace(chr(10), '\\n')}")

    mean_bpt = c_meta["train"]["bpt"]
    # Core & Bridge run once per 2 tokens! Folded tied head runs once per token.
    act_per_tok = pc["outer"] + 0.5 * (pc["bridge"] + pc["core"]) + (cfg.vocab_size * cfg.d_model)
    act_per_byte = (act_per_tok / max(1.0, mean_bpt)) / 1e6

    # KV-cache ratio vs B0 (full causal outer = 2 full + 3 half-len = 3.5 eff banks vs B0's 8)
    core_kv_banks = sum(1 for l in model.core_layers if not l.is_shared_kv)
    eff_banks = (cfg.n_enc_layers + cfg.n_dec_layers) + 0.5 * core_kv_banks
    kv_ratio_vs_b0 = (eff_banks / mean_bpt) / (8.0 / 3.0546)

    print("\n====================================================================================")
    print("50.3 MB CONTROLLED SCORECARD: Hourglass-MorphChar-13M vs V5-2, R4c (19.0M), & B0 (19.2M)")
    print("====================================================================================")
    print(f"  {'Model @ 50.3 MB Exact Byte Parity':36s} | {'Params':>6s} | {'Act/B':>5s} | {'KV':>5s} | {'RAM GB':>6s} | {'Speed B/s':>10s} | {'Code64':>6s} | {'Edu64':>6s} | {'CodeFull':>8s} | {'EduFull':>7s}")
    print("  " + "-" * 122)
    print(f"  {'B0: Base-Fair-20M (8L, 16k BPE,K=1)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'1.00x':>5s} | {'3.99':>6s} | {'110,538':>10s} | {'1.5060':>6s} | {'1.7960':>6s} | {'(250M:.93)':>8s} | {'(1.47)':>7s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Core)':36s} | {'19.03M':>6s} | {'6.27M':>5s} | {'0.36x':>5s} | {'4.43':>6s} | {'108,037':>10s} | {'1.7037':>6s} | {'1.8520':>6s} | {'(250M:1.28)':>8s} | {'(1.70)':>7s}")
    print(f"  {'V5-2: MorphChar-v3-11M (flat 8L)':36s} | {'10.63M':>6s} | {'4.52M':>5s} | {'0.60x':>5s} | {'4.55':>6s} | {'97,791':>10s} | {'1.5745':>6s} | {'1.9074':>6s} | {'1.5431':>8s} | {'1.9660':>7s}")
    print(
        f"  {'V6-0: Hourglass-MC-13M (2:1 Core)':36s} | {pc['total']/1e6:5.2f}M | {act_per_byte:4.2f}M | "
        f"{kv_ratio_vs_b0:4.2f}x | {peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['bpb_64_seqs']:6.4f} | "
        f"{ve_final['bpb_64_seqs']:6.4f} | {vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f}"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "layer_token_steps": layer_tok_steps,
        "act_m_per_byte": round(act_per_byte, 3),
        "kv_ratio_vs_b0": round(kv_ratio_vs_b0, 3),
        "tokenizer_bpt": c_meta,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb": round(peak_gb, 3),
        "val_edu": ve_final,
        "val_code": vc_final,
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "edu_0_core": ve_zcore["full_bpb"],
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_core": vc_zcore["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
    }
    (out_dir / "summary_m9.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
