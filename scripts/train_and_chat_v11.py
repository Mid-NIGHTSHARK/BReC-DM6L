"""
BReC-v11-Final Chatbot Trainer (Assistant-Only Masked SFT) + Live Streaming Terminal CLI.
  - Auto-waits cleanly if run_m25b_b0_muon_fix.py is currently using the M4 Max GPU (disable with --no-wait).
  - Loads BReC-v11-Final-18M (or 7M) in FP32 master precision, fine-tunes with assistant-only loss masking
    (~5 min on M4 Max), saves checkpoint, and drops immediately into a streaming interactive chat CLI.
  - Supports instant switching between /r2 (Fused R=2 ~1,400 tok/s) and /r3 (Fused R=3 deepest answers).
"""
import argparse
import codecs
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from tokenizers import Tokenizer

from brec.morphchar import byte_level_token_to_bytes, extract_vocab_byte_tables
from brec.morphloop_v11_final import (
    MorphLoopV11FinalConfig,
    MorphLoopV11FinalModel,
    StaticV11FinalEngine,
    make_v11_final_18m_config,
)

USER_TAG = "<|user|>\n"
ASST_TAG = "\n<|assistant|>\n"
END_TAG = "\n<|end|>\n"


def wait_for_b0_fix_if_running():
    while True:
        res = subprocess.run(["pgrep", "-f", "run_m25b_b0_muon_fix.py"], capture_output=True, text=True)
        if res.returncode != 0:
            break
        print(f"[{time.strftime('%H:%M:%S')}] Waiting for B0-Muon benchmark to finish before using M4 Max GPU ...", flush=True)
        time.sleep(20)


def encode_sft_examples(
    jsonl_path: Path, tokenizer: Tokenizer, max_len: int = 512
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Encodes dialogues with exact assistant-only loss masking (0 on user prompts, 1 on assistant + <|end|>)."""
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    u_ids = list(tokenizer.encode(USER_TAG).ids)
    a_ids = list(tokenizer.encode(ASST_TAG).ids)
    e_ids = list(tokenizer.encode(END_TAG).ids)

    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line).get("messages", [])
        toks: List[int] = []
        mask: List[float] = []
        for m in msgs:
            role, content = m["role"], m["content"].strip()
            if role == "user":
                seg = u_ids + list(tokenizer.encode(content).ids)
                toks.extend(seg)
                mask.extend([0.0] * len(seg))
            elif role == "assistant":
                reply = list(tokenizer.encode(content).ids) + e_ids
                toks.extend(a_ids)
                mask.extend([0.0] * len(a_ids))
                toks.extend(reply)
                mask.extend([1.0] * len(reply))
        if len(toks) < 12 or sum(mask) < 4:
            continue
        toks = toks[:max_len]
        mask = mask[:max_len]
        pad = max_len - len(toks)
        if pad > 0:
            toks.extend([0] * pad)
            mask.extend([0.0] * pad)
        pairs.append((np.asarray(toks, dtype=np.int32), np.asarray(mask, dtype=np.float32)))
    return pairs


def load_v11_model(size: str, ckpt_path: Path, tok_path: Path):
    tokenizer = Tokenizer.from_file(str(tok_path))
    vb_np, _ = extract_vocab_byte_tables(tokenizer, max_token_bytes=12)
    cfg = make_v11_final_18m_config(seq_len=512) if size == "18m" else MorphLoopV11FinalConfig(seq_len=512)
    model = MorphLoopV11FinalModel(cfg, vb_np)
    model.load_weights(str(ckpt_path))
    model.set_dtype(mx.float32)  # Full FP32 precision for clean SFT & crisp inference
    mx.eval(model.parameters())
    return model, tokenizer


def run_sft(
    model: MorphLoopV11FinalModel,
    tokenizer: Tokenizer,
    data_path: Path,
    out_ckpt: Path,
    steps: int = 600,
    micro_batch: int = 4,
    lr: float = 2.0e-4,
    max_len: int = 512,
):
    pairs = encode_sft_examples(data_path, tokenizer, max_len=max_len)
    assert len(pairs) >= micro_batch * 2, f"Need at least {micro_batch * 2} SFT examples, got {len(pairs)}"
    print(f"Loaded {len(pairs):,} masked SFT dialogues (max_len={max_len}). Starting {steps} steps (FP32, mx.checkpoint=True)...")

    warmup = max(20, steps // 10)
    sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, lr, warmup), optim.cosine_decay(lr, max(1, steps - warmup), lr * 0.05)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.01)

    def loss_fn(m, x, lmask):
        h, e_eff = m.forward_hidden(x, use_checkpoint=True)
        logits = h[:, :-1, :] @ e_eff.T
        targets = x[:, 1:]
        ce = nn.losses.cross_entropy(logits, targets, reduction="none").astype(mx.float32)
        m_shift = lmask[:, 1:]
        return mx.sum(ce * m_shift) / mx.maximum(mx.sum(m_shift), 1.0)

    vg = nn.value_and_grad(model, loss_fn)

    def c_grad_fn(x, lm):
        loss, grads = vg(model, x, lm)
        return loss, grads

    def c_apply_fn(g0, g1):
        grads = tree_map(lambda a, b: 0.5 * (a + b), g0, g1)
        grads, gnorm = optim.clip_grad_norm(grads, 1.0)
        opt.update(model, grads)
        return gnorm, opt.learning_rate

    c_grad = mx.compile(c_grad_fn, inputs=[model.state], outputs=[model.state])
    c_apply = mx.compile(c_apply_fn, inputs=[model.state, opt.state], outputs=[model.state, opt.state])

    rng = np.random.default_rng(42)
    n = len(pairs)
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    def _sample_batch():
        idx = rng.integers(0, n, size=micro_batch)
        x = mx.array(np.stack([pairs[i][0] for i in idx]), dtype=mx.int32)
        m = mx.array(np.stack([pairs[i][1] for i in idx]), dtype=mx.float32)
        return x, m

    for step in range(steps):
        x0, m0 = _sample_batch()
        l0, g0 = c_grad(x0, m0)
        mx.eval(l0, g0)
        x1, m1 = _sample_batch()
        l1, g1 = c_grad(x1, m1)
        mx.eval(l1, g1)
        gn, cur_lr = c_apply(g0, g1)
        mx.eval(model.state, opt.state, gn, cur_lr)

        if step == 0 or (step + 1) % 100 == 0 or step == steps - 1:
            dt = time.perf_counter() - t0
            loss_v = 0.5 * (float(l0.item()) + float(l1.item()))
            ram = mx.get_peak_memory() / (1024 ** 3)
            print(f"  SFT step={step+1:4d}/{steps} | loss={loss_v:.4f} | lr={float(cur_lr.item()):.2e} | RAM={ram:.2f} GB | {dt:.1f}s")

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(out_ckpt))
    print(f"Saved chat checkpoint -> {out_ckpt} (total {(time.perf_counter() - t0)/60:.1f} min)\n")


def _sample_token(logits_1d: mx.array, history: List[int], temp: float, top_p: float, rep_penalty: float) -> int:
    l_np = np.asarray(logits_1d.astype(mx.float32), dtype=np.float32).copy()
    if rep_penalty > 1.0 and history:
        uniq = list(set(history[-64:]))
        vals = l_np[uniq]
        l_np[uniq] = np.where(vals > 0.0, vals / rep_penalty, vals * rep_penalty)
    if temp <= 1e-4:
        return int(np.argmax(l_np))
    l_np = l_np / temp
    l_np -= np.max(l_np)
    probs = np.exp(l_np)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        csum = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        return int(np.random.choice(keep, p=p_keep))
    return int(np.random.choice(len(probs), p=probs))


def run_interactive_chat(
    model: MorphLoopV11FinalModel,
    tokenizer: Tokenizer,
    size_label: str,
    n_loops: int = 3,
    temp: float = 0.5,
    top_p: float = 0.9,
    max_new_tokens: int = 256,
):
    eng = StaticV11FinalEngine(model, global_cap=4096)
    print("========================================================================")
    print(f"  BReC-v11-Final ({size_label}) Local Chat | Depth-2 Global-NoPE + Static Ring KV")
    print("  Commands: /r2 (fast ~1,400 tok/s) | /r3 (deep) | /reset | /quit")
    print("========================================================================")

    turns: List[Tuple[str, str]] = []
    stop_markers = ("<|end|>", "<|user|>")
    hold_back = max(len(s) for s in stop_markers)

    while True:
        try:
            user_msg = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_msg:
            continue
        if user_msg == "/quit":
            break
        if user_msg == "/reset":
            turns.clear()
            print("  [Conversation cleared]")
            continue
        if user_msg == "/r2":
            n_loops = 2
            print("  [Switched to Fused R=2 Fast Mode]")
            continue
        if user_msg == "/r3":
            n_loops = 3
            print("  [Switched to Fused R=3 Deep Mode]")
            continue

        # Build multi-turn prompt (trim oldest turns if approaching 3,500 tokens)
        prompt = ""
        for u, a in turns[-6:]:
            prompt += f"{USER_TAG}{u}{ASST_TAG}{a}{END_TAG}"
        prompt += f"{USER_TAG}{user_msg}{ASST_TAG}"
        prompt_ids = list(tokenizer.encode(prompt).ids)
        if len(prompt_ids) > 3500:
            prompt_ids = prompt_ids[-3500:]

        print("BReC > ", end="", flush=True)
        t0 = time.perf_counter()
        logits_pre, state = eng.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
        nxt = _sample_token(logits_pre[0, -1, :], prompt_ids, temp, top_p, 1.12)
        mx.eval(state["glb_k"], state["coda_k"])

        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        history = list(prompt_ids)
        buf = ""
        printed_len = 0
        gen_toks = 0
        td0 = time.perf_counter()

        for _ in range(max_new_tokens):
            if state["offset"] >= eng.cap:
                break
            history.append(nxt)
            gen_toks += 1
            buf += dec.decode(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))

            hit = -1
            for sm in stop_markers:
                idx = buf.find(sm)
                if idx != -1:
                    hit = idx if hit == -1 else min(hit, idx)
            if hit != -1:
                if hit > printed_len:
                    print(buf[printed_len:hit], end="", flush=True)
                buf = buf[:hit]
                break

            safe_end = max(printed_len, len(buf) - hold_back)
            if safe_end > printed_len:
                print(buf[printed_len:safe_end], end="", flush=True)
                printed_len = safe_end

            lt = eng.decode_one(nxt, state)
            nxt = _sample_token(lt, history, temp, top_p, 1.12)
        else:
            if len(buf) > printed_len:
                print(buf[printed_len:], end="", flush=True)

        dec_sec = max(1e-6, time.perf_counter() - td0)
        kv_kb = eng.live_kv_fp16_kb(state["offset"], n_loops=n_loops)
        tps = gen_toks / dec_sec
        print(f"\n  [{size_label} | Fused R={n_loops} | {tps:,.0f} tok/s | {kv_kb:.1f} KB KV | ctx={state['offset']} toks]")
        turns.append((user_msg, buf.strip()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["18m", "7m"], default="18m")
    p.add_argument("--data", type=str, default="data/sft_v11_chat/sft_train.jsonl")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--chat-only", action="store_true")
    p.add_argument("--temp", type=float, default=0.45)
    p.add_argument("--loops", type=int, choices=[2, 3], default=3)
    args = p.parse_args()

    tok_path = Path("data/mix_250mb/mc8k_v3/morphchar_8192.json")
    base_ckpt = Path(
        "runs/m25_overnight/5_v11_final_18m_500m/model.safetensors"
        if args.size == "18m"
        else "runs/m25_overnight/3_v11_final_7m_250m/model.safetensors"
    )
    chat_ckpt = Path(f"runs/m25_chat_v11_{args.size}/chat_model.safetensors")

    if not args.chat_only:
        if not args.no_wait:
            wait_for_b0_fix_if_running()
        model, tok = load_v11_model(args.size, base_ckpt, tok_path)
        run_sft(model, tok, Path(args.data), chat_ckpt, steps=args.steps, lr=args.lr)
    else:
        model, tok = load_v11_model(args.size, chat_ckpt, tok_path)

    run_interactive_chat(model, tok, args.size.upper(), n_loops=args.loops, temp=args.temp)


if __name__ == "__main__":
    main()
