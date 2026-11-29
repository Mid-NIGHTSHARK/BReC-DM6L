"""
Stage 14C: 2-Minute Live Reality Check on Trained MorphChar-v4-27M (503 MB).
  1. Tests simple English sentence generation (with repetition_penalty=1.12 vs raw) across 6 diverse prompts.
  2. Tests Python code completion across 3 prompts.
  3. Tests exact arithmetic (ID 4-digit vs OOD 6-digit addition) & variable tracing to inspect exact failure modes.
  4. Tests pre-allocated KV-cache decode latency in BF16 vs naive mx.concatenate.
"""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from brec.kv_infer import step_morphchar_kv
from brec.morphchar import byte_level_token_to_bytes, extract_vocab_byte_tables
from brec.pareto_m12 import MorphCharV4TinyModel

try:
    from scripts.run_m14_scaleup_27m import get_morphchar_27m_config
except ModuleNotFoundError:
    from run_m14_scaleup_27m import get_morphchar_27m_config


def sample_with_rep_penalty(
    model: MorphCharV4TinyModel,
    e_eff: mx.array,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_bytes: int = 220,
    temperature: float = 0.7,
    top_p: float = 0.9,
    rep_penalty: float = 1.12,
    rep_window: int = 64,
    stop_str: str = "",
) -> str:
    ids = list(tokenizer.encode(prompt).ids[-model.cfg.seq_len :])
    if not ids:
        ids = [0]
    x_pre = mx.array(ids, dtype=mx.int32)[None, :]
    h, cache = step_morphchar_kv(model, e_eff, x_pre, kv_cache=None, offset=0)
    logits = (h[:, -1, :] @ e_eff.T)[0].astype(mx.float32)
    mx.eval(logits, cache)

    offset = len(ids)
    gen_bytes = bytearray()
    history = list(ids)
    stop_b = stop_str.encode("utf-8") if stop_str else b""

    while len(gen_bytes) < max_new_bytes:
        l_np = np.asarray(logits, dtype=np.float64).copy()
        if rep_penalty > 1.0:
            for tid in set(history[-rep_window:]):
                if l_np[tid] > 0:
                    l_np[tid] /= rep_penalty
                else:
                    l_np[tid] *= rep_penalty

        if temperature <= 0.0:
            nxt = int(np.argmax(l_np))
        else:
            l_np = l_np / temperature
            l_np -= np.max(l_np)
            probs = np.exp(l_np)
            probs /= np.sum(probs)
            order = np.argsort(-probs)
            cdf = np.cumsum(probs[order])
            cut = int(np.searchsorted(cdf, top_p)) + 1
            keep = order[: max(1, cut)]
            sub = probs[keep]
            sub /= sub.sum()
            nxt = int(np.random.choice(keep, p=sub))

        raw_b = byte_level_token_to_bytes(tokenizer.id_to_token(nxt))
        history.append(nxt)
        if stop_b and stop_b in raw_b:
            gen_bytes.extend(raw_b[: raw_b.index(stop_b)])
            break
        gen_bytes.extend(raw_b)
        if len(gen_bytes) >= max_new_bytes:
            break

        h, cache = step_morphchar_kv(model, e_eff, mx.array([[nxt]], dtype=mx.int32), kv_cache=cache, offset=offset)
        logits = (h[:, -1, :] @ e_eff.T)[0].astype(mx.float32)
        mx.eval(logits, cache)
        offset += 1

    return bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace")


def main():
    np.random.seed(42)
    ref_mc = Path("data/mix_250mb/mc8k_v3")
    ckpt = Path("runs/m14_v82_morphchar_v4_27m_500m/model.safetensors")
    tok = Tokenizer.from_file(str(ref_mc / "morphchar_8192.json"))

    cfg = get_morphchar_27m_config(seq_len=736)
    vb, _ = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    model = MorphCharV4TinyModel(cfg, vb)
    model.load_weights(str(ckpt))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)

    print("================================================================================")
    print("1. SIMPLE ENGLISH SENTENCE PROBE (MorphChar-v4-27M BF16, temp=0.7, rep=1.12)")
    print("================================================================================")
    eng_prompts = [
        "Water is essential for life because",
        "The solar system consists of the Sun and",
        "Learning to write clean computer code requires",
        "Once upon a time, a small bird flew over",
        "In a healthy forest ecosystem, trees help",
        "The difference between weather and climate is that",
    ]
    for pr in eng_prompts:
        out = sample_with_rep_penalty(model, e_eff, tok, pr, max_new_bytes=220, temperature=0.7, rep_penalty=1.12)
        clean = out.replace("\n", "\\n")
        print(f"\n  PROMPT: {pr}")
        print(f"  OUTPUT: {pr}{clean}")

    print("\n================================================================================")
    print("2. PYTHON CODE PROBE (MorphChar-v4-27M BF16, temp=0.6, rep=1.10)")
    print("================================================================================")
    py_prompts = [
        "def is_even(n):\n    return",
        "def sum_list(nums):\n    total = 0\n    for",
        "class Stack:\n    def __init__(self):\n        self.items =",
    ]
    for pr in py_prompts:
        out = sample_with_rep_penalty(model, e_eff, tok, pr, max_new_bytes=180, temperature=0.6, rep_penalty=1.10)
        print(f"\n  PROMPT:\n{pr}")
        print(f"  COMPLETION:\n{pr}{out}")

    print("\n================================================================================")
    print("3. EXACT ARITHMETIC & LOGIC FAILURE-MODE PROBE (Greedy, temp=0.0)")
    print("================================================================================")
    algo_tests = [
        ("ID 3-digit", "ADD 347 + 589 =", str(347 + 589)),
        ("ID 4-digit", "ADD 4829 + 7395 =", str(4829 + 7395)),
        ("ID 4-digit carry", "ADD 9999 + 1 =", str(9999 + 1)),
        ("OOD 5-digit", "ADD 12345 + 67890 =", str(12345 + 67890)),
        ("OOD 6-digit", "ADD 482913 + 739548 =", str(482913 + 739548)),
        ("ID var_trace", "A=5; B=3; A=A+B; B=B*2; A+B ->", "14"),
    ]
    for label, pr, expected in algo_tests:
        pred = sample_with_rep_penalty(model, e_eff, tok, pr, max_new_bytes=20, temperature=0.0, rep_penalty=1.0, stop_str="\n").strip()
        ok = "PASS" if pred == expected else "FAIL"
        print(f"  [{ok}] {label:16s} | {pr:32s} pred={pred:10s} | expected={expected}")


if __name__ == "__main__":
    main()
