"""
BReC-v11-Final Chatbot SFT v2 (Full-Epoch FP32 Training + Best-Val Checkpoint + BF16 1,300+ tok/s Chat).
  - Trains for 3 full shuffled epochs on data/sft_v11_chat_v2/ (~3.5 min on M4 Max).
  - Evaluates held-out SFT val_loss periodically and saves the best checkpoint.
  - Switches inference engine to BF16 with cold-compile warmup -> 1,200-1,400+ tok/s streaming from Turn 1.
  - Runs an automated 6-prompt evaluation suite immediately after SFT (greeting, math, Python, science,
    pasted config retrieval, and Python code tracing) before optional interactive chat!
"""
import argparse
import codecs
import json
from pathlib import Path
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

BENCH_PROMPTS = [
    ("Greeting", "Hello! Who are you?"),
    ("Arithmetic", "What is 245 + 318?"),
    ("Python", "Write a Python function to check if a number is prime."),
    ("Science", "Why is water important for the human body?"),
    (
        "In-Context Config Lookup",
        "Look at the configuration below and tell me the value of max_retries:\n"
        "db_port = 5432\ntimeout_sec = 30\nmax_retries = 7\ncache_mb = 256\n"
        "# log 0: status=ok latency=12ms\n# log 1: status=ok latency=9ms",
    ),
    (
        "Code Trace",
        "Trace this Python code and give the final value of x:\nx = 6\ny = 9\nx = x + y\nx = x + 4",
    ),
]


def encode_sft_examples(
    jsonl_path: Path, tokenizer: Tokenizer, max_len: int = 384
) -> List[Tuple[np.ndarray, np.ndarray]]:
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
        if len(toks) < 10 or sum(mask) < 4:
            continue
        toks = toks[:max_len]
        mask = mask[:max_len]
        pad = max_len - len(toks)
        if pad > 0:
            toks.extend([0] * pad)
            mask.extend([0.0] * pad)
        pairs.append((np.asarray(toks, dtype=np.int32), np.asarray(mask, dtype=np.float32)))
    return pairs


def load_v11_model(size: str, ckpt_path: Path, tok_path: Path, dtype=mx.float32):
    tokenizer = Tokenizer.from_file(str(tok_path))
    vb_np, _ = extract_vocab_byte_tables(tokenizer, max_token_bytes=12)
    cfg = make_v11_final_18m_config(seq_len=384) if size == "18m" else MorphLoopV11FinalConfig(seq_len=384)
    model = MorphLoopV11FinalModel(cfg, vb_np)
    model.load_weights(str(ckpt_path))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model, tokenizer


def eval_sft_val(model: MorphLoopV11FinalModel, val_pairs: List[Tuple[np.ndarray, np.ndarray]], batch_size: int = 8) -> float:
    tot_nll, tot_toks = 0.0, 0.0
    for i in range(0, len(val_pairs), batch_size):
        chunk = val_pairs[i : i + batch_size]
        x = mx.array(np.stack([p[0] for p in chunk]), dtype=mx.int32)
        lm = mx.array(np.stack([p[1] for p in chunk]), dtype=mx.float32)
        h, e_eff = model.forward_hidden(x, use_checkpoint=False)
        logits = h[:, :-1, :] @ e_eff.T
        ce = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none").astype(mx.float32)
        m_s = lm[:, 1:]
        nll = mx.sum(ce * m_s)
        cnt = mx.sum(m_s)
        mx.eval(nll, cnt)
        tot_nll += float(nll.item())
        tot_toks += float(cnt.item())
    return tot_nll / max(1.0, tot_toks)


def run_sft_v2(
    model: MorphLoopV11FinalModel,
    tokenizer: Tokenizer,
    data_dir: Path,
    out_ckpt: Path,
    epochs: int = 3,
    micro_batch: int = 4,
    lr: float = 1.8e-4,
    max_len: int = 384,
):
    tr_pairs = encode_sft_examples(data_dir / "sft_train_v2.jsonl", tokenizer, max_len=max_len)
    va_pairs = encode_sft_examples(data_dir / "sft_val_v2.jsonl", tokenizer, max_len=max_len)
    eff_bs = micro_batch * 2
    steps_per_ep = max(1, len(tr_pairs) // eff_bs)
    total_steps = epochs * steps_per_ep
    warmup = max(40, total_steps // 12)
    print(
        f"Loaded train={len(tr_pairs):,} | val={len(va_pairs):,} (max_len={max_len}) | "
        f"{epochs} full epochs = {total_steps} steps (FP32, mx.checkpoint=True)"
    )

    sched = optim.join_schedules(
        [optim.linear_schedule(1e-6, lr, warmup), optim.cosine_decay(lr, max(1, total_steps - warmup), lr * 0.05)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, betas=[0.9, 0.95], weight_decay=0.01)

    def loss_fn(m, x, lmask):
        h, e_eff = m.forward_hidden(x, use_checkpoint=True)
        logits = h[:, :-1, :] @ e_eff.T
        ce = nn.losses.cross_entropy(logits, x[:, 1:], reduction="none").astype(mx.float32)
        m_s = lmask[:, 1:]
        return mx.sum(ce * m_s) / mx.maximum(mx.sum(m_s), 1.0)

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
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    init_val = eval_sft_val(model, va_pairs)
    best_val = init_val
    print(f"  [VAL step=   0/{total_steps}] init_val_loss={init_val:.4f}")

    step = 0
    ema_loss = None
    for ep in range(epochs):
        order = rng.permutation(len(tr_pairs))
        for bi in range(steps_per_ep):
            i0 = order[bi * eff_bs : bi * eff_bs + micro_batch]
            i1 = order[bi * eff_bs + micro_batch : (bi + 1) * eff_bs]
            x0 = mx.array(np.stack([tr_pairs[i][0] for i in i0]), dtype=mx.int32)
            m0 = mx.array(np.stack([tr_pairs[i][1] for i in i0]), dtype=mx.float32)
            l0, g0 = c_grad(x0, m0)
            mx.eval(l0, g0)

            x1 = mx.array(np.stack([tr_pairs[i][0] for i in i1]), dtype=mx.int32)
            m1 = mx.array(np.stack([tr_pairs[i][1] for i in i1]), dtype=mx.float32)
            l1, g1 = c_grad(x1, m1)
            mx.eval(l1, g1)

            gn, cur_lr = c_apply(g0, g1)
            mx.eval(model.state, opt.state, gn, cur_lr)

            loss_v = 0.5 * (float(l0.item()) + float(l1.item()))
            ema_loss = loss_v if ema_loss is None else 0.95 * ema_loss + 0.05 * loss_v
            step += 1

            if step == 1 or step % 250 == 0 or step == total_steps:
                dt = time.perf_counter() - t0
                ram = mx.get_peak_memory() / (1024 ** 3)
                if step % 500 == 0 or step == total_steps:
                    vl = eval_sft_val(model, va_pairs)
                    mark = ""
                    if vl < best_val:
                        best_val = vl
                        model.save_weights(str(out_ckpt))
                        mark = " *BEST*"
                    print(
                        f"  [VAL ep={ep+1} step={step:4d}/{total_steps}] ema_tr={ema_loss:.4f} | "
                        f"val_loss={vl:.4f}{mark} | lr={float(cur_lr.item()):.2e} | RAM={ram:.2f} GB | {dt:.1f}s"
                    )
                else:
                    print(
                        f"  ep={ep+1} step={step:4d}/{total_steps} | ema_tr={ema_loss:.4f} | "
                        f"lr={float(cur_lr.item()):.2e} | RAM={ram:.2f} GB | {dt:.1f}s"
                    )

    if not out_ckpt.exists():
        model.save_weights(str(out_ckpt))
    print(f"Best chat checkpoint saved -> {out_ckpt} (best_val_loss={best_val:.4f}, total {(time.perf_counter()-t0)/60:.1f} min)\n")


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


def generate_reply(
    eng: StaticV11FinalEngine,
    tokenizer: Tokenizer,
    prompt_str: str,
    n_loops: int = 3,
    temp: float = 0.0,
    top_p: float = 0.9,
    rep_penalty: float = 1.15,
    max_new_tokens: int = 200,
    stream: bool = False,
) -> Tuple[str, float, float, int]:
    prompt_ids = list(tokenizer.encode(prompt_str).ids)
    if len(prompt_ids) > 3500:
        prompt_ids = prompt_ids[-3500:]

    logits_pre, state = eng.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
    nxt = _sample_token(logits_pre[0, -1, :], prompt_ids, temp, top_p, rep_penalty)
    mx.eval(state["glb_k"], state["coda_k"])

    stop_markers = ("<|end|>", "<|user|>", "\nYou >")
    hold_back = max(len(s) for s in stop_markers)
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
            if stream and hit > printed_len:
                print(buf[printed_len:hit], end="", flush=True)
            buf = buf[:hit]
            break

        safe_end = max(printed_len, len(buf) - hold_back)
        if stream and safe_end > printed_len:
            print(buf[printed_len:safe_end], end="", flush=True)
            printed_len = safe_end

        lt = eng.decode_one(nxt, state)
        nxt = _sample_token(lt, history, temp, top_p, rep_penalty)
    else:
        if stream and len(buf) > printed_len:
            print(buf[printed_len:], end="", flush=True)

    mx.eval(state["glb_k"], state["coda_k"])
    dec_sec = max(1e-6, time.perf_counter() - td0)
    kv_kb = eng.live_kv_fp16_kb(state["offset"], n_loops=n_loops)
    return buf.strip(), gen_toks / dec_sec, kv_kb, state["offset"]


def build_bf16_chat_engine(model: MorphLoopV11FinalModel, tokenizer: Tokenizer) -> StaticV11FinalEngine:
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    eng = StaticV11FinalEngine(model, global_cap=4096)
    # Warm up both Fused R=2 & Fused R=3 Metal kernels once so Turn 1 runs at full speed!
    for r_m in (2, 3):
        _ = generate_reply(eng, tokenizer, f"{USER_TAG}Hi{ASST_TAG}", n_loops=r_m, max_new_tokens=8, stream=False)
    return eng


def run_benchmark_prompts(eng: StaticV11FinalEngine, tokenizer: Tokenizer, size_label: str):
    print("========================================================================")
    print(f"  POST-SFT 6-PROMPT VERIFICATION SUITE ({size_label} BF16 | Greedy temp=0.0)")
    print("========================================================================")
    for tag, q in BENCH_PROMPTS:
        prompt = f"{USER_TAG}{q}{ASST_TAG}"
        ans, tps, kv_kb, ctx = generate_reply(eng, tokenizer, prompt, n_loops=3, temp=0.0, max_new_tokens=160)
        print(f"\n[{tag}] You > {q}")
        print(f"BReC (R=3 | {tps:,.0f} tok/s | {kv_kb:.1f} KB KV | ctx={ctx}) >\n{ans}")
        if tag == "Python":
            ans2, tps2, kv2, _ = generate_reply(eng, tokenizer, prompt, n_loops=2, temp=0.0, max_new_tokens=160)
            print(f"BReC (R=2 | {tps2:,.0f} tok/s | {kv2:.1f} KB KV) >\n{ans2}")


def run_interactive_chat(
    eng: StaticV11FinalEngine,
    tokenizer: Tokenizer,
    size_label: str,
    n_loops: int = 3,
    temp: float = 0.35,
):
    print("\n========================================================================")
    print(f"  BReC-v11-Final ({size_label} BF16) Local Chat | Static Ring KV")
    print("  Commands: /r2 (fast ~1,400 tok/s) | /r3 (deep) | /reset | /single | /quit")
    print("========================================================================")
    turns: List[Tuple[str, str]] = []
    single_turn = False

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
        if user_msg == "/single":
            single_turn = not single_turn
            print(f"  [Single-turn mode = {single_turn}]")
            continue
        if user_msg == "/r2":
            n_loops = 2
            print("  [Switched to Fused R=2 Fast Mode]")
            continue
        if user_msg == "/r3":
            n_loops = 3
            print("  [Switched to Fused R=3 Deep Mode]")
            continue

        prompt = ""
        if not single_turn:
            for u, a in turns[-2:]:  # Cap history at last 2 turns so micro-LM stays crisp
                prompt += f"{USER_TAG}{u}{ASST_TAG}{a}{END_TAG}"
        prompt += f"{USER_TAG}{user_msg}{ASST_TAG}"

        print("BReC > ", end="", flush=True)
        ans, tps, kv_kb, ctx = generate_reply(
            eng, tokenizer, prompt, n_loops=n_loops, temp=temp, max_new_tokens=200, stream=True
        )
        print(f"\n  [{size_label} BF16 | Fused R={n_loops} | {tps:,.0f} tok/s | {kv_kb:.1f} KB KV | ctx={ctx} toks]")
        turns.append((user_msg, ans))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["18m", "7m"], default="18m")
    p.add_argument("--data-dir", type=str, default="data/sft_v11_chat_v2")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--chat-only", action="store_true")
    p.add_argument("--no-interactive", action="store_true")
    p.add_argument("--temp", type=float, default=0.35)
    p.add_argument("--loops", type=int, choices=[2, 3], default=3)
    args = p.parse_args()

    tok_path = Path("data/mix_250mb/mc8k_v3/morphchar_8192.json")
    base_ckpt = Path(
        "runs/m25_overnight/5_v11_final_18m_500m/model.safetensors"
        if args.size == "18m"
        else "runs/m25_overnight/3_v11_final_7m_250m/model.safetensors"
    )
    chat_ckpt = Path(f"runs/m25_chat_v11_{args.size}_v2/chat_model.safetensors")

    if not args.chat_only:
        model, tok = load_v11_model(args.size, base_ckpt, tok_path, dtype=mx.float32)
        run_sft_v2(model, tok, Path(args.data_dir), chat_ckpt, epochs=args.epochs, lr=args.lr)
        # Reload best validation checkpoint for inference
        model, tok = load_v11_model(args.size, chat_ckpt, tok_path, dtype=mx.bfloat16)
    else:
        model, tok = load_v11_model(args.size, chat_ckpt, tok_path, dtype=mx.bfloat16)

    eng = build_bf16_chat_engine(model, tok)
    if not args.chat_only:
        run_benchmark_prompts(eng, tok, args.size.upper())
    if not args.no_interactive:
        run_interactive_chat(eng, tok, args.size.upper(), n_loops=args.loops, temp=args.temp)


if __name__ == "__main__":
    main()
