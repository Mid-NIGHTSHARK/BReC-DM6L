"""
Milestone 11: BReC-v8 (MorphChar-v4-12M) Controlled 50.33 MB Race — AdamW vs Moonlight-Scaled Muon.
  - Builds & caches Leading-Space Digit-Atomic mc8k_v3 tokenizer & uint16 shards strictly on train.bin.
  - Exact B=8 x 2 FP32 micro-batch parity with B0 (~1,530 steps, ~32.8 KB/step), plus a 2-second
    post-training BF16 Peak RAM & Speed probe for complete hardware transparency.
  - Full 4.19 MB exact-byte eval + X-Ray (0_CHAR, 0_EID) + 200 ID / 200 OOD Algo (leading-space clean) +
    1-pass lossless speculative stats + full scorecard vs frozen B0 (19.2M) & R4c (19.0M).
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
from brec.morphchar import build_morphchar_tokenizer, extract_vocab_byte_tables
from brec.morphchar_v4 import MORPHCHAR_V3_PATTERN, MorphCharV4Config, MorphCharV4Model
from brec.muon import Muon
from scripts.run_m8_morphchar import FastTokenLoader, encode_file_to_u16, eval_full_shard


def _strip_single_trailing_space(prompt: str) -> str:
    if prompt.endswith(" ") and (not prompt.endswith("  ")) and (not prompt.endswith("\n ")):
        return prompt[:-1]
    return prompt


def eval_algo_clean(
    model: MorphCharV4Model,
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
        raw_p = item["prompt"]
        p_clean = _strip_single_trailing_space(raw_p)
        sep = raw_p[len(p_clean) :]
        ans = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        per_task[t_name]["total"] += 1

        pred, _ = model.generate(p_clean, tokenizer, max_new_bytes=16, temperature=0.0, stop_char="\n")
        if pred.strip() == ans:
            correct += 1
            per_task[t_name]["correct"] += 1

        p_ids = tokenizer.encode("\n" + p_clean).ids[-model.cfg.seq_len :]
        f_ids = tokenizer.encode("\n" + p_clean + sep + ans + "\n").ids[-model.cfg.seq_len :]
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
        total_ans_bytes += len((sep + ans + "\n").encode("utf-8"))

    n = max(1, len(pairs))
    return {
        "exact_match": round(correct / n, 4),
        "answer_bpb": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
        "prefix_aligned_frac": round(prefix_aligned / n, 4),
        "correct": correct,
        "total": len(pairs),
        "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
    }


def _is_muon_matrix(path: str, param: mx.array) -> bool:
    if param.ndim != 2 or min(param.shape) < 32:
        return False
    for skip in ("id_emb", "id_up", "char_emb", "char_down", "char_up", "lm_head"):
        if skip in path:
            return False
    return True


def build_v4_trainer(
    model: MorphCharV4Model,
    tok_byte_lens_mx: mx.array,
    opt_type: str,
    peak_lr: float,
    adam_lr: float,
    total_steps: int,
    warmup_steps: int,
):
    if opt_type == "adamw":
        sched = optim.join_schedules(
            [
                optim.linear_schedule(1e-6, peak_lr, warmup_steps),
                optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
            ],
            [warmup_steps],
        )
        opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.1)
        lr_owner = opt
    elif opt_type == "muon":
        muon_sched = optim.join_schedules(
            [
                optim.linear_schedule(1e-6, peak_lr, warmup_steps),
                optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
            ],
            [warmup_steps],
        )
        adam_sched = optim.join_schedules(
            [
                optim.linear_schedule(1e-6, adam_lr, warmup_steps),
                optim.cosine_decay(adam_lr, max(1, total_steps - warmup_steps), adam_lr * 0.1),
            ],
            [warmup_steps],
        )
        opt_muon = Muon(learning_rate=muon_sched, momentum=0.95, weight_decay=0.05, nesterov=True, ns_steps=5)
        opt_adam = optim.AdamW(learning_rate=adam_sched, betas=[0.9, 0.95], weight_decay=0.1)
        opt = optim.MultiOptimizer([opt_muon, opt_adam], [_is_muon_matrix])
        lr_owner = opt_muon
    else:
        raise ValueError(f"Unknown opt_type: {opt_type}")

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
        return gnorm, lr_owner.learning_rate

    c_grad = mx.compile(micro_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(apply_two_grads, inputs=[model.state, opt.state], outputs=[model.state, opt.state])
    return opt, c_grad, c_apply


def probe_bf16_efficiency(cfg: MorphCharV4Config, vocab_bytes_np: np.ndarray, tok_byte_lens_mx: mx.array, bpt: float, opt_type: str) -> Tuple[float, float]:
    """2-second BF16 Peak RAM & Throughput measurement (compare directly vs B0 BF16 = 2.00 GB, 113K B/s)."""
    mx.clear_cache()
    mx.reset_peak_memory()
    m = MorphCharV4Model(cfg, vocab_bytes_np)
    m.set_dtype(mx.bfloat16)
    mx.eval(m.parameters())
    opt, c_grad, c_apply = build_v4_trainer(m, tok_byte_lens_mx, opt_type, 2e-3, 1.2e-3, 100, 10)
    batch = mx.random.randint(0, cfg.vocab_size, (8, cfg.seq_len), dtype=mx.int32)

    l0, bp0, g0 = c_grad(batch)
    mx.eval(l0, bp0, g0)
    l1, bp1, g1 = c_grad(batch)
    mx.eval(l1, bp1, g1)
    gn, lr = c_apply(g0, g1)
    mx.eval(m.state, opt.state, gn, lr)

    t0 = time.perf_counter()
    for _ in range(5):
        l0, bp0, g0 = c_grad(batch)
        mx.eval(l0, bp0, g0)
        l1, bp1, g1 = c_grad(batch)
        mx.eval(l1, bp1, g1)
        gn, lr = c_apply(g0, g1)
        mx.eval(m.state, opt.state, gn, lr)
    dt = time.perf_counter() - t0
    ram_gb = mx.get_peak_memory() / (1024 ** 3)
    bps = (5 * 16 * (cfg.seq_len - 1) * bpt) / max(1e-6, dt)
    return round(ram_gb, 2), round(bps, 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--opt", type=str, default="adamw", choices=["adamw", "muon"])
    p.add_argument("--data-dir", type=str, default="data/mix_250mb")
    p.add_argument("--out-dir", type=str, default="runs/m11_v8_morphchar_v4_12m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=1.2e-3)
    p.add_argument("--adam-lr", type=float, default=1.2e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())

    cfg = MorphCharV4Config()
    cache_dir = data_dir / cfg.tokenizer_tag
    tok_path = cache_dir / f"morphchar_{cfg.vocab_size}.json"
    cache_meta_path = cache_dir / "meta.json"

    t_tok = time.perf_counter()
    if tok_path.exists() and cache_meta_path.exists():
        tokenizer = Tokenizer.from_file(str(tok_path))
        c_meta = json.loads(cache_meta_path.read_text())
        print(f"Loaded cached {cfg.tokenizer_tag} tokenizer & shards from {cache_dir}")
    else:
        print(f"Building Leading-Space Digit-Atomic {cfg.tokenizer_tag} ({cfg.vocab_size}) strictly on train.bin...")
        tokenizer = build_morphchar_tokenizer(
            meta["shards"]["train"]["byte_path"],
            tok_path,
            vocab_size=cfg.vocab_size,
            sample_mb=64.0,
            pattern=MORPHCHAR_V3_PATTERN,
        )
        c_meta = {}
        for sh_name in ("train", "val_edu", "val_code"):
            c_meta[sh_name] = encode_file_to_u16(
                meta["shards"][sh_name]["byte_path"], cache_dir / f"{sh_name}.u16.bin", tokenizer
            )
        cache_meta_path.write_text(json.dumps(c_meta, indent=2))
        print(f"  Built & encoded train/val_edu/val_code in {time.perf_counter()-t_tok:.1f}s")

    print(
        f"  {cfg.tokenizer_tag} Compression (BPT): "
        f"train={c_meta['train']['bpt']:.4f} (vs B0 16k: 3.0546) | "
        f"val_edu={c_meta['val_edu']['bpt']:.4f} (vs B0: 4.1544) | "
        f"val_code={c_meta['val_code']['bpt']:.4f} (vs B0: 3.1531)"
    )

    cfg.seq_len = int(round((2048.0 / c_meta["train"]["bpt"]) / 32.0) * 32)
    vocab_bytes_np, tok_byte_lens_np = extract_vocab_byte_tables(tokenizer, max_token_bytes=cfg.max_token_bytes)
    tok_byte_lens_mx = mx.array(tok_byte_lens_np, dtype=mx.int32)

    model = MorphCharV4Model(cfg, vocab_bytes_np)
    mx.eval(model.parameters())
    pc = model.count_parameters()
    layer_tok_steps = cfg.n_layers * cfg.seq_len

    print("====================================================================================")
    print(
        f"MILESTONE 11 ({args.opt.upper()}): BReC-v8 ({cfg.name}) | Total={pc['total']/1e6:.2f}M "
        f"(FullRankCharHead8k={pc['char_head']/1e6:.2f}M | Core8L_ReLU2_Gated_2:1KV={pc['core']/1e6:.2f}M | MTP1={pc['mtp']/1e6:.2f}M)"
    )
    print(
        f"  seq_len={cfg.seq_len} (~{cfg.seq_len * c_meta['train']['bpt']:.0f} B) | "
        f"layer-token steps={layer_tok_steps} vs B0's 5,376 ({100*(layer_tok_steps/5376 - 1):+.1f}%)"
    )
    print("====================================================================================")

    val_edu_arr = np.fromfile(str(cache_dir / "val_edu.u16.bin"), dtype=np.uint16)
    val_code_arr = np.fromfile(str(cache_dir / "val_code.u16.bin"), dtype=np.uint16)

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

    opt, c_grad, c_apply = build_v4_trainer(
        model, tok_byte_lens_mx, args.opt, args.peak_lr, args.adam_lr, total_steps, warmup_steps
    )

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
    print(f"FINAL FULL-SHARD 4.19 MB EVAL ({args.opt.upper()}) + X-RAY + ALGO + DEMOS + BF16 PROBE")
    print("====================================================================================")
    ve_final = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    vc_final = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8)
    ve_zc = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    vc_zc = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_char=True, max_seqs=64)
    ve_ze = eval_full_shard(model, val_edu_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)
    vc_ze = eval_full_shard(model, val_code_arr, tok_byte_lens_mx, cfg.seq_len, batch_size=8, zero_eid=True, max_seqs=64)

    print(f"  Learned char_alpha={float(model.char_alpha.item()):.4f}")
    print(
        f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} | 64={ve_final['bpb_64_seqs']:.4f} "
        f"| 0_CHAR={ve_zc['full_bpb']:.4f} | 0_EID={ve_ze['full_bpb']:.4f} | exact_BPT={ve_final['exact_bpt']:.3f}"
    )
    print(
        f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} | 64={vc_final['bpb_64_seqs']:.4f} "
        f"| 0_CHAR={vc_zc['full_bpb']:.4f} | 0_EID={vc_ze['full_bpb']:.4f} | exact_BPT={vc_final['exact_bpt']:.3f}"
    )

    algo_id = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo_clean(model, tokenizer, data_dir, "eval_algo_ood", max_samples=200)
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that"),
        ("english_2", "In modern computer architecture, memory bandwidth"),
        ("python", "def fibonacci(n):\n    if"),
        ("python_2", "def binary_search(arr, target):\n    left, right ="),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + 1-Pass Lossless Speculative B/pass:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, _ = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.7, top_p=0.9, use_speculative=False)
        _, spec_st = model.generate(pr, tokenizer, max_new_bytes=128, temperature=0.0, use_speculative=True)
        demos[tag] = {"text": txt, "spec_stats": spec_st}
        print(f"    [{tag:9s} | spec={spec_st['bytes_per_pass']:.2f} B/pass]: {txt.replace(chr(10), '\\n')}")

    bf16_gb, bf16_bps = probe_bf16_efficiency(cfg, vocab_bytes_np, tok_byte_lens_mx, c_meta["train"]["bpt"], args.opt)
    print(f"\n  BF16 Probe (B=8x2, {args.opt.upper()}): Peak RAM = {bf16_gb:.2f} GB (vs B0 BF16: 2.00 GB) | Speed = {bf16_bps:,.0f} B/s (vs B0 BF16: 113K)")

    mean_bpt = c_meta["train"]["bpt"]
    act_per_byte = ((pc["core"] + cfg.vocab_size * cfg.d_model) / max(1.0, mean_bpt)) / 1e6
    kv_banks = sum(1 for l in model.layers if not l.is_shared_kv)
    d_head = cfg.d_model // cfg.n_heads
    kv_ratio_vs_b0 = (kv_banks * cfg.n_kv_heads * d_head / mean_bpt) / (8.0 * 2.0 * 64.0 / 3.0546)

    print("\n====================================================================================")
    print(f"50.3 MB CONTROLLED SCORECARD: MorphChar-v4-12M ({args.opt.upper()}) vs B0 (19.2M) & R4c (19.0M)")
    print("====================================================================================")
    print(f"  {'Model @ 50.3 MB Exact Byte Parity':36s} | {'Params':>6s} | {'Act/B':>5s} | {'KV':>5s} | {'RAM GB':>6s} | {'Speed B/s':>10s} | {'Code64':>6s} | {'Edu64':>6s} | {'CodeFull':>8s} | {'EduFull':>7s}")
    print("  " + "-" * 122)
    print(f"  {'B0: Base-Fair-20M (8L, 16k BPE,K=1)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'1.00x':>5s} | {'3.99':>6s} | {'110,538':>10s} | {'1.5060':>6s} | {'1.7960':>6s} | {'(250M:.93)':>8s} | {'(1.47)':>7s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Core)':36s} | {'19.03M':>6s} | {'6.27M':>5s} | {'0.36x':>5s} | {'4.43':>6s} | {'108,037':>10s} | {'1.7037':>6s} | {'1.8520':>6s} | {'(250M:1.28)':>8s} | {'(1.70)':>7s}")
    print(f"  {'V5-2: MorphChar-v3-11M (4k,AdamW)':36s} | {'10.63M':>6s} | {'4.52M':>5s} | {'0.60x':>5s} | {'4.55':>6s} | {'97,791':>10s} | {'1.5745':>6s} | {'1.9074':>6s} | {'1.5431':>8s} | {'1.9660':>7s}")
    label = f"V8: MorphChar-v4-12M ({args.opt.upper()})"
    print(
        f"  {label:36s} | {pc['total']/1e6:5.2f}M | {act_per_byte:4.2f}M | "
        f"{kv_ratio_vs_b0:4.2f}x | {peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['bpb_64_seqs']:6.4f} | "
        f"{ve_final['bpb_64_seqs']:6.4f} | {vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f}"
    )

    summary = {
        "opt": args.opt,
        "config": cfg.__dict__,
        "params": pc,
        "layer_token_steps": layer_tok_steps,
        "act_m_per_byte": round(act_per_byte, 3),
        "kv_ratio_vs_b0": round(kv_ratio_vs_b0, 3),
        "tokenizer_bpt": c_meta,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb_fp32": round(peak_gb, 3),
        "peak_gb_bf16": bf16_gb,
        "speed_bf16_bps": bf16_bps,
        "val_edu": ve_final,
        "val_code": vc_final,
        "xray": {
            "char_alpha": round(float(model.char_alpha.item()), 4),
            "edu_0_char": ve_zc["full_bpb"],
            "edu_0_eid": ve_ze["full_bpb"],
            "code_0_char": vc_zc["full_bpb"],
            "code_0_eid": vc_ze["full_bpb"],
        },
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
    }
    (out_dir / "summary_m11.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
