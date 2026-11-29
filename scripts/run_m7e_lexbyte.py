"""
Milestone 7E: BReC-v4 (LexByte-13M) Exact 50.33 MB Controlled Race on M4 Max.
  - Builds 4,096-entry morphological shortlist strictly on train.bin (zero val/test leakage).
  - Logs exact shortlist hit-rate (% patches & % bytes) on val_edu & val_code BEFORE training.
  - Separated B=8x2 compiled microbatch training with step timing profiler.
  - Full 4.19 MB exact lossless chain-rule BPB (decomposed into head + escape + tail_spell) +
    ZERO_CORE X-Ray + 200 ID / 200 OOD Algo + 4 Demo Generations + side-by-side scorecard.
"""
import argparse
import json
import math
from pathlib import Path
import time
from typing import Dict, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

from brec.eval import TASK_NAMES
from brec.lexbyte import LexByteConfig, LexByteModel, PatchShortlist
from brec.patchbyte import PAD_BYTE, pack_bytes_to_patches


def make_lexbyte_windows(
    raw: bytes,
    shortlist: PatchShortlist,
    seq_patches: int,
    p_max: int,
    split_digits: bool,
    code_delims: bool,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    patches, _, _, _, _ = pack_bytes_to_patches(
        raw,
        max_patches=None,
        p_max=p_max,
        include_tail=False,
        split_digits=split_digits,
        code_delims=code_delims,
    )
    n_seq = len(patches) // seq_patches
    p_win = patches[: n_seq * seq_patches].reshape(n_seq, seq_patches, p_max)
    id_win = shortlist.map_patches_array(p_win)

    eval_p = p_win[:, 1:, :]
    eval_ids = id_win[:, 1:]
    valid_bytes = eval_p < PAD_BYTE
    patch_lens = np.sum(valid_bytes, axis=-1)
    is_head = eval_ids < shortlist.spell_id
    stats = {
        "n_seqs": float(n_seq),
        "eval_bytes": float(np.sum(patch_lens)),
        "mean_bpp": round(float(np.mean(patch_lens)), 3),
        "head_patch_pct": round(100.0 * float(np.mean(is_head)), 2),
        "head_byte_pct": round(100.0 * float(np.sum(patch_lens[is_head]) / max(1, np.sum(patch_lens))), 2),
    }
    return p_win, id_win, stats


class RandomLexByteLoader:
    def __init__(
        self,
        byte_path: str,
        shortlist: PatchShortlist,
        seq_patches: int = 448,
        p_max: int = 8,
        split_digits: bool = True,
        code_delims: bool = True,
        seed: int = 42,
    ):
        self.raw = Path(byte_path).read_bytes()
        self.n_total = len(self.raw)
        self.shortlist = shortlist
        self.seq_patches = seq_patches
        self.p_max = p_max
        self.split_digits = split_digits
        self.code_delims = code_delims
        self.max_slice = seq_patches * p_max
        self.rng = np.random.default_rng(seed)

    def next_batch(self, batch_size: int) -> Tuple[mx.array, mx.array, int]:
        seqs = np.empty((batch_size, self.seq_patches, self.p_max), dtype=np.uint16)
        offsets = self.rng.integers(0, self.n_total - self.max_slice - 256, size=batch_size)
        total_bytes = 0
        for i, pos in enumerate(offsets):
            p0 = int(pos)
            nl = self.raw.find(b"\n", p0, p0 + 128)
            if nl != -1:
                p0 = nl + 1
            chunk = self.raw[p0 : p0 + self.max_slice]
            p_arr, consumed, _, _, _ = pack_bytes_to_patches(
                chunk,
                max_patches=self.seq_patches,
                p_max=self.p_max,
                split_digits=self.split_digits,
                code_delims=self.code_delims,
            )
            seqs[i] = p_arr
            total_bytes += consumed
        ids = self.shortlist.map_patches_array(seqs)
        return mx.array(seqs, dtype=mx.int32), mx.array(ids, dtype=mx.int32), total_bytes


def eval_full_shard(
    model: LexByteModel,
    p_win: np.ndarray,
    id_win: np.ndarray,
    batch_size: int = 8,
    zero_core: bool = False,
) -> Dict[str, float]:
    n_batches = len(p_win) // batch_size
    cum_head = 0.0
    cum_esc = 0.0
    cum_tail = 0.0
    cum_bytes = 0.0
    bpb_64 = None
    t0 = time.perf_counter()

    for bi in range(n_batches):
        px = mx.array(p_win[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        ix = mx.array(id_win[bi * batch_size : (bi + 1) * batch_size], dtype=mx.int32)
        out = model.compute_loss(px, ix, skip_first_patch=True, zero_core=zero_core, include_aux=False)
        mx.eval(out["head_nll_sum"], out["escape_nll_sum"], out["tail_spell_nll_sum"], out["n_bytes"])
        cum_head += float(out["head_nll_sum"].item())
        cum_esc += float(out["escape_nll_sum"].item())
        cum_tail += float(out["tail_spell_nll_sum"].item())
        cum_bytes += float(out["n_bytes"].item())
        if (bi + 1) * batch_size == 64:
            bpb_64 = (cum_head + cum_esc + cum_tail) / (cum_bytes * math.log(2.0))

    dt = max(1e-6, time.perf_counter() - t0)
    denom = max(1.0, cum_bytes) * math.log(2.0)
    full_bpb = (cum_head + cum_esc + cum_tail) / denom
    return {
        "full_bpb": round(full_bpb, 4),
        "bpb_64_seqs": round(bpb_64 if bpb_64 is not None else full_bpb, 4),
        "head_bpb": round(cum_head / denom, 4),
        "escape_bpb": round(cum_esc / denom, 4),
        "tail_spell_bpb": round(cum_tail / denom, 4),
        "bytes_eval": float(cum_bytes),
        "eval_bps": round(cum_bytes / dt, 0),
    }


def eval_algo(
    model: LexByteModel,
    shortlist: PatchShortlist,
    data_dir: Path,
    split_name: str,
    max_samples: int = 200,
) -> Dict[str, object]:
    pairs = json.loads((data_dir / f"{split_name}.json").read_text())[:max_samples]
    correct = 0
    per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}
    total_nll = 0.0
    total_ans_bytes = 0

    for item in pairs:
        prompt = item["prompt"]
        ans = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        per_task[t_name]["total"] += 1

        pred, _ = model.generate(prompt, shortlist, max_new_bytes=16, temperature=0.0, stop_char="\n")
        if pred.strip() == ans:
            correct += 1
            per_task[t_name]["correct"] += 1

        # Exact conditional chain-rule NLL of (ans + "\n") given ("\n" + prompt)
        p_raw = ("\n" + prompt).encode("utf-8")
        a_raw = (ans + "\n").encode("utf-8")
        p_comp, _, p_tail, _, _ = pack_bytes_to_patches(
            p_raw,
            p_max=model.p_max,
            include_tail=False,
            split_digits=model.cfg.split_digits,
            code_delims=model.cfg.code_delims,
        )
        full_arr, _, _, _, _ = pack_bytes_to_patches(
            p_raw + a_raw,
            p_max=model.p_max,
            include_tail=True,
            split_digits=model.cfg.split_digits,
            code_delims=model.cfg.code_delims,
        )
        full_ids = shortlist.map_patches_array(full_arr)
        px = mx.array(full_arr, dtype=mx.int32)[None, :, :]
        ix = mx.array(full_ids, dtype=mx.int32)[None, :]
        h_logits, b_logits = model(px, ix, zero_core=False, detach_head_dec=False)

        start_m = len(p_comp)
        if p_tail:
            # Prompt ends cleanly in spaces for all algo prompts; fallback slices answer patches directly
            start_m = max(1, len(full_arr) - len(a_raw))

        h_ce = nn.losses.cross_entropy(h_logits[0, start_m:, :], ix[0, start_m:], reduction="none").astype(mx.float32)
        tgt_b = px[0, start_m:, :]
        b_mask = (tgt_b < PAD_BYTE).astype(mx.float32)
        safe_b = mx.where(tgt_b < PAD_BYTE, tgt_b, 0)
        b_ce = mx.sum(
            nn.losses.cross_entropy(b_logits[0, start_m:, :, :], safe_b, reduction="none").astype(mx.float32) * b_mask,
            axis=-1,
        )
        is_tail = (ix[0, start_m:] == model.spell_id).astype(mx.float32)
        nll = mx.sum(h_ce + is_tail * b_ce)
        mx.eval(nll)
        total_nll += float(nll.item())
        total_ans_bytes += len(a_raw)

    n = max(1, len(pairs))
    return {
        "exact_match": round(correct / n, 4),
        "answer_bpb": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
        "correct": correct,
        "total": len(pairs),
        "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
    }


def build_lexbyte_trainer(model: LexByteModel, peak_lr: float, total_steps: int, warmup_steps: int):
    sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, peak_lr, warmup_steps),
            optim.cosine_decay(peak_lr, max(1, total_steps - warmup_steps), peak_lr * 0.1),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.1)

    def loss_fn(m, px, ix):
        out = m.compute_loss(px, ix, skip_first_patch=True, include_aux=True)
        return out["loss"], out["exact_bpb"], out["tail_patch_frac"]

    vg = nn.value_and_grad(model, loss_fn)

    def micro_grad_fn(px: mx.array, ix: mx.array):
        (loss, bpb, tfrac), grads = vg(model, px, ix)
        return loss, bpb, tfrac, grads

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
    p.add_argument("--out-dir", type=str, default="runs/m7e_v4_lexbyte_13m_50m")
    p.add_argument("--train-mb", type=float, default=50.33)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--peak-lr", type=float, default=1.0e-3)
    p.add_argument("--vocab-shortlist", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "meta.json").read_text())

    cfg = LexByteConfig(vocab_shortlist=args.vocab_shortlist)
    shortlist_path = data_dir / f"lexbyte_shortlist_{cfg.vocab_shortlist}.json"
    t_sl = time.perf_counter()
    if shortlist_path.exists():
        shortlist = PatchShortlist.load(shortlist_path)
        print(f"Loaded cached train-only shortlist from {shortlist_path} ({len(shortlist.id_to_bytes)} + <SPELL>)")
    else:
        print(f"Building {cfg.vocab_shortlist}-entry morphological shortlist strictly on train.bin (64 MiB sample)...")
        shortlist = PatchShortlist.build_from_train_bytes(
            meta["shards"]["train"]["byte_path"],
            vocab_size=cfg.vocab_shortlist,
            sample_mb=64.0,
            p_max=cfg.p_max,
            split_digits=cfg.split_digits,
            code_delims=cfg.code_delims,
        )
        shortlist.save(shortlist_path)
        print(f"  Built & saved shortlist in {time.perf_counter()-t_sl:.2f}s -> {shortlist_path}")

    model = LexByteModel(cfg)
    mx.eval(model.parameters())
    pc = model.count_parameters()

    print("====================================================================================")
    print(
        f"MILESTONE 7E: BReC-v4 ({cfg.name}) | Total={pc['total']/1e6:.2f}M "
        f"(TiedHead4k={pc['head_tied']/1e6:.2f}M | Enc={pc['encoder']/1e6:.2f}M | "
        f"Core8L={pc['core']/1e6:.2f}M | SpellMicroDec={pc['micro_decoder']/1e6:.2f}M)"
    )
    print("====================================================================================")

    t_pk = time.perf_counter()
    ve_p, ve_id, ve_st = make_lexbyte_windows(
        Path(meta["shards"]["val_edu"]["byte_path"]).read_bytes(),
        shortlist,
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
    )
    vc_p, vc_id, vc_st = make_lexbyte_windows(
        Path(meta["shards"]["val_code"]["byte_path"]).read_bytes(),
        shortlist,
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
    )
    print(f"Packed 100% validation shards in {time.perf_counter()-t_pk:.2f}s:")
    print(
        f"  val_edu : {int(ve_st['n_seqs'])} seqs | {ve_st['mean_bpp']:.2f} B/patch | "
        f"4k Head Coverage = {ve_st['head_patch_pct']:.1f}% patches ({ve_st['head_byte_pct']:.1f}% bytes)"
    )
    print(
        f"  val_code: {int(vc_st['n_seqs'])} seqs | {vc_st['mean_bpp']:.2f} B/patch | "
        f"4k Head Coverage = {vc_st['head_patch_pct']:.1f}% patches ({vc_st['head_byte_pct']:.1f}% bytes)"
    )

    loader = RandomLexByteLoader(
        meta["shards"]["train"]["byte_path"],
        shortlist,
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
        seed=args.seed,
    )
    _, _, probe_bytes = loader.next_batch(256)
    mean_b_per_seq = probe_bytes / 256.0
    eff_bytes_per_step = mean_b_per_seq * args.micro_batch * 2
    target_bytes = int(round(args.train_mb * 1_000_000))
    total_steps = max(20, int(round(target_bytes / eff_bytes_per_step)))
    warmup_steps = max(20, int(0.05 * total_steps))
    loader = RandomLexByteLoader(
        meta["shards"]["train"]["byte_path"],
        shortlist,
        cfg.seq_patches,
        cfg.p_max,
        cfg.split_digits,
        cfg.code_delims,
        seed=args.seed,
    )
    print(
        f"  Balanced train probe (256 seqs): {mean_b_per_seq/cfg.seq_patches:.2f} B/patch ({mean_b_per_seq:.0f} B/seq) | "
        f"eff_batch={eff_bytes_per_step/1024:.1f} KB/step (B={args.micro_batch}x2 separated) | "
        f"target={target_bytes/1e6:.2f} MB => {total_steps} steps (warmup={warmup_steps})"
    )

    opt, c_grad, c_apply = build_lexbyte_trainer(model, args.peak_lr, total_steps, warmup_steps)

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
        px0, ix0, b0 = loader.next_batch(args.micro_batch)
        tl1 = time.perf_counter()
        l0, bp0, tf0, g0 = c_grad(px0, ix0)
        mx.eval(l0, bp0, tf0, g0)
        tg1 = time.perf_counter()

        px1, ix1, b1 = loader.next_batch(args.micro_batch)
        tl2 = time.perf_counter()
        l1, bp1, tf1, g1 = c_grad(px1, ix1)
        mx.eval(l1, bp1, tf1, g1)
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
                f"  [PROFILE steps 1..20] loader={1000*t_load_acc/20.0:.1f}ms | "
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
                "grad_norm": round(float(gnorm.item()), 4),
                "bytes_per_sec": round(bps, 0),
                "peak_gb": round(peak_gb, 3),
            }
            if step in eval_points:
                if step == total_steps - 1:
                    ve = eval_full_shard(model, ve_p, ve_id, batch_size=8)
                    vc = eval_full_shard(model, vc_p, vc_id, batch_size=8)
                    rec["val_edu_full"] = ve["full_bpb"]
                    rec["val_edu_64"] = ve["bpb_64_seqs"]
                    rec["val_code_full"] = vc["full_bpb"]
                    rec["val_code_64"] = vc["bpb_64_seqs"]
                else:
                    ve = eval_full_shard(model, ve_p[:64], ve_id[:64], batch_size=8)
                    vc = eval_full_shard(model, vc_p[:64], vc_id[:64], batch_size=8)
                    rec["val_edu_64"] = ve["full_bpb"]
                    rec["val_code_64"] = vc["full_bpb"]
                print(
                    f"  [EVAL step={step:4d} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f}] "
                    f"Code64={rec['val_code_64']:.4f} Edu64={rec['val_edu_64']:.4f} | "
                    f"RAM={peak_gb:.2f} GB | Speed={bps:,.0f} B/s"
                )
            else:
                print(
                    f"  step={step:4d}/{total_steps} | {bytes_seen/1e6:5.1f} MB | lr={rec['lr']:.5f} | "
                    f"train_bpb={rec['train_bpb']:.4f} | gnorm={rec['grad_norm']:.3f} | "
                    f"RAM={peak_gb:.2f} GB | {bps:,.0f} B/s"
                )
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    total_sec = time.perf_counter() - t_start
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    avg_bps = bytes_seen / max(1e-6, total_sec)
    model.save_weights(str(out_dir / "model.safetensors"))

    print("\n====================================================================================")
    print("FINAL FULL-SHARD 4.19 MB EXACT CHAIN-RULE BPB + DECOMPOSITION + X-RAY + ALGO + DEMOS")
    print("====================================================================================")
    ve_final = eval_full_shard(model, ve_p, ve_id, batch_size=8)
    vc_final = eval_full_shard(model, vc_p, vc_id, batch_size=8)
    ve_zc = eval_full_shard(model, ve_p[:32], ve_id[:32], batch_size=8, zero_core=True)
    vc_zc = eval_full_shard(model, vc_p[:32], vc_id[:32], batch_size=8, zero_core=True)
    algo_id = eval_algo(model, shortlist, data_dir, "eval_algo_id", max_samples=200)
    algo_ood = eval_algo(model, shortlist, data_dir, "eval_algo_ood", max_samples=200)

    print(
        f"  val_edu  (100% 4.19 MB): FULL={ve_final['full_bpb']:.4f} "
        f"[head={ve_final['head_bpb']:.3f} + esc={ve_final['escape_bpb']:.3f} + spell={ve_final['tail_spell_bpb']:.3f}] "
        f"| 64_seqs={ve_final['bpb_64_seqs']:.4f} | 0_CORE={ve_zc['full_bpb']:.4f}"
    )
    print(
        f"  val_code (100% 4.19 MB): FULL={vc_final['full_bpb']:.4f} "
        f"[head={vc_final['head_bpb']:.3f} + esc={vc_final['escape_bpb']:.3f} + spell={vc_final['tail_spell_bpb']:.3f}] "
        f"| 64_seqs={vc_final['bpb_64_seqs']:.4f} | 0_CORE={vc_zc['full_bpb']:.4f}"
    )
    print(f"  Algo ID  (200 samples) : {algo_id}")
    print(f"  Algo OOD (200 samples) : {algo_ood}")

    demo_prompts = [
        ("english", "The history of science shows that "),
        ("english_2", "In modern computer architecture, memory bandwidth "),
        ("python", "def fibonacci(n):\n    if "),
        ("python_2", "def binary_search(arr, target):\n    left, right = "),
    ]
    print("\n  Sampled Generations (temp=0.7, top_p=0.9) + Atomic-Head Hit Rate:")
    demos = {}
    for tag, pr in demo_prompts:
        txt, st = model.generate(pr, shortlist, max_new_bytes=128, temperature=0.7, top_p=0.9)
        demos[tag] = {"text": txt, "stats": st}
        print(
            f"    [{tag:9s} | {st['bytes_per_core_call']:.2f} B/core | {st['atomic_head_frac']*100:4.1f}% atomic]: "
            f"{txt.replace(chr(10), '\\n')}"
        )

    mean_bpp = 0.5 * (ve_st["mean_bpp"] + vc_st["mean_bpp"])
    tail_frac = 1.0 - 0.005 * (ve_st["head_patch_pct"] + vc_st["head_patch_pct"])
    act_per_byte = ((pc["head_tied"] + pc["encoder"] + pc["core"]) / max(1.0, mean_bpp) + tail_frac * pc["micro_decoder"]) / 1e6

    print("\n====================================================================================")
    print("50.3 MB CONTROLLED SCORECARD: LexByte-13M vs PatchByte-v3, R4c (19.0M), & B0 (19.2M)")
    print("====================================================================================")
    print(f"  {'Model @ 50.3 MB Exact Byte Parity':36s} | {'Params':>6s} | {'Act/B':>5s} | {'RAM GB':>6s} | {'Speed B/s':>10s} | {'Code64':>6s} | {'Edu64':>6s} | {'CodeFull':>8s} | {'EduFull':>7s}")
    print("  " + "-" * 114)
    print(f"  {'B0: Base-Fair-20M (8L, 16k BPE)':36s} | {'19.18M':>6s} | {'6.28M':>5s} | {'3.99':>6s} | {'110,538':>10s} | {'1.5060':>6s} | {'1.7960':>6s} | {'(250M:.93)':>8s} | {'(1.47)':>7s}")
    print(f"  {'R4c: ByteHash-v2c-20M (4L Core)':36s} | {'19.03M':>6s} | {'6.27M':>5s} | {'4.43':>6s} | {'108,037':>10s} | {'1.7037':>6s} | {'1.8520':>6s} | {'(250M:1.28)':>8s} | {'(1.70)':>7s}")
    print(f"  {'V3-2: PatchByte-v3 (CodeMorph+DH)':36s} | {'14.77M':>6s} | {'3.30M':>5s} | {'2.95':>6s} | {'116,989':>10s} | {'1.9511':>6s} | {'1.8537':>6s} | {'1.8270':>8s} | {'1.9167':>7s}")
    print(
        f"  {'V4-0: LexByte-13M (4k Head+<SPELL>)':36s} | {pc['total']/1e6:5.2f}M | {act_per_byte:4.2f}M | "
        f"{peak_gb:6.2f} | {avg_bps:10,.0f} | {vc_final['bpb_64_seqs']:6.4f} | {ve_final['bpb_64_seqs']:6.4f} | "
        f"{vc_final['full_bpb']:8.4f} | {ve_final['full_bpb']:7.4f}"
    )

    summary = {
        "config": cfg.__dict__,
        "params": pc,
        "act_m_per_byte": round(act_per_byte, 3),
        "val_edu_coverage": ve_st,
        "val_code_coverage": vc_st,
        "bytes_seen": bytes_seen,
        "total_sec": round(total_sec, 1),
        "avg_bytes_per_sec": round(avg_bps, 0),
        "peak_gb": round(peak_gb, 3),
        "val_edu": ve_final,
        "val_code": vc_final,
        "zero_core_edu": ve_zc["full_bpb"],
        "zero_core_code": vc_zc["full_bpb"],
        "algo_id": algo_id,
        "algo_ood": algo_ood,
        "demos": demos,
    }
    (out_dir / "summary_m7e.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
