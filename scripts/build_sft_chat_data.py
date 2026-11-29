"""
CPU-only SFT Chat Dataset Builder for BReC-v11-Final (18M / 7M).
  - Pulls concise multi-turn dialogues from HuggingFaceTB/smol-smoltalk if online & `datasets` is installed.
  - Always mixes in high-signal local dialogues tailored to BReC-v11's strengths:
      * Identity & casual conversation
      * Clean textbook Python helpers
      * 3-4 digit arithmetic & variable tracing
      * In-context config / passkey extraction (teaches Depth-2 Global-NoPE real long-context Q&A!)
  - Output: data/sft_v11_chat/sft_train.jsonl (pure CPU, zero GPU usage).
"""
import argparse
import json
from pathlib import Path
import random


IDENTITY_PAIRS = [
    ("Hi!", "Hello! I'm BReC-v11, a lightweight recurrent language model running locally on Apple Silicon. How can I help you?"),
    ("Hello, who are you?", "Hi! I am BReC-v11, a compact 18M-parameter MorphLoop assistant built on Apple Silicon. I can help with short Python code, basic explanations, and reading pasted text."),
    ("What can you do?", "I can write short Python functions, trace simple code, do basic arithmetic, and extract facts from text or configs you paste into our chat."),
    ("How are you?", "Doing great and running fast locally! What would you like to work on today?"),
    ("Thanks!", "You're welcome! Let me know if you need anything else."),
    ("Tell me about your architecture.", "I use a recurrent MorphLoop core with sliding-window RoPE for local syntax, a single Depth-2 Global-NoPE memory bank for long-range lookup, and a folded CharHead-8k vocabulary."),
]

PYTHON_PAIRS = [
    (
        "Write a Python function to check if a number is prime.",
        "```python\ndef is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\nThis checks divisors up to the square root of `n`.",
    ),
    (
        "Write a Python function to compute the nth Fibonacci number.",
        "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\nIt runs in O(n) time and O(1) space.",
    ),
    (
        "How do I reverse a string in Python?",
        "You can use slice syntax:\n```python\ndef reverse_string(s):\n    return s[::-1]\n```",
    ),
    (
        "Write a Python function to check if a word is a palindrome.",
        "```python\ndef is_palindrome(text):\n    cleaned = text.lower().replace(' ', '')\n    return cleaned == cleaned[::-1]\n```",
    ),
    (
        "Write binary search in Python.",
        "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
    (
        "Write a Python function to compute factorial iteratively.",
        "```python\ndef factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n```",
    ),
    (
        "How do I count word frequencies in a string in Python?",
        "```python\nfrom collections import Counter\n\ndef word_counts(text):\n    return dict(Counter(text.lower().split()))\n```",
    ),
    (
        "Write a Python function to flatten a list of lists.",
        "```python\ndef flatten(nested):\n    return [item for sublist in nested for item in sublist]\n```",
    ),
    (
        "Write a Python function to find the maximum value in a list without using max().",
        "```python\ndef find_max(nums):\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best\n```",
    ),
    (
        "Write a Python function to remove duplicates from a list while preserving order.",
        "```python\ndef unique_ordered(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```",
    ),
]

SCIENCE_QA = [
    ("Why is water important for the human body?", "Water helps regulate body temperature, transports nutrients and oxygen through the blood, lubricates joints, and removes waste products."),
    ("What is photosynthesis?", "Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into glucose (sugar) and oxygen."),
    ("What is the difference between RAM and storage?", "RAM is fast, temporary memory used for active programs and clears when powered off. Storage (like an SSD) is slower but keeps files permanently."),
    ("What is a CPU?", "A CPU (Central Processing Unit) is the main processor in a computer that executes instructions, performs calculations, and coordinates hardware."),
    ("Why is the sky blue?", "Sunlight scatters off molecules in Earth's atmosphere, and shorter blue wavelengths scatter much more strongly than longer red wavelengths."),
    ("What is gravity?", "Gravity is the attractive force between objects with mass. It keeps planets in orbit around stars and holds us on Earth."),
    ("What is an algorithm?", "An algorithm is a clear, step-by-step set of instructions for solving a problem or completing a computation."),
    ("What is a hash map or dictionary?", "A dictionary (hash map) stores key-value pairs so you can look up, insert, or delete values in average O(1) constant time."),
]


def _make_lookup_example(rng: random.Random) -> dict:
    """Generates randomized in-context config/passkey Q&A to train Global-NoPE retrieval."""
    keys = ["db_port", "max_retries", "timeout_sec", "batch_size", "cache_mb", "worker_id", "secret_code", "rate_limit"]
    rng.shuffle(keys)
    n_keys = rng.randint(4, 7)
    chosen = keys[:n_keys]
    kv = {k: str(rng.randint(10, 9999)) for k in chosen}
    target = rng.choice(chosen)

    filler = ""
    if rng.random() < 0.65:
        n_rep = rng.randint(1, 5)
        filler = "\n".join(
            f"# log entry {i}: service healthy, latency={rng.randint(2, 40)}ms" for i in range(n_rep * 3)
        ) + "\n"

    cfg_block = "\n".join(f"{k} = {v}" for k, v in kv.items())
    if rng.random() < 0.5:
        body = cfg_block + "\n" + filler
    else:
        body = filler + cfg_block
    user = f"Look at the configuration below and tell me the value of `{target}`:\n{body}"
    asst = f"The value of `{target}` is `{kv[target]}`."
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]}


def _make_math_or_trace_example(rng: random.Random) -> dict:
    if rng.random() < 0.5:
        a = rng.randint(12, 999)
        b = rng.randint(12, 999)
        return {
            "messages": [
                {"role": "user", "content": f"What is {a} + {b}?"},
                {"role": "assistant", "content": f"{a} + {b} = {a + b}."},
            ]
        }
    a, b = rng.randint(1, 15), rng.randint(1, 15)
    c = rng.randint(1, 9)
    return {
        "messages": [
            {"role": "user", "content": f"Trace this Python code and give the final value of x:\nx = {a}\ny = {b}\nx = x + y\nx = x + {c}"},
            {"role": "assistant", "content": f"First `x` starts at {a}. Adding `y` ({b}) gives {a + b}, and adding {c} gives `{a + b + c}`."},
        ]
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="data/sft_v11_chat/sft_train.jsonl")
    p.add_argument("--smol-limit", type=int, default=12000)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []

    # 1. Local high-signal examples (oversampled gently so tiny 18M locks in format + lookup + Python)
    for _ in range(40):
        for u, a in IDENTITY_PAIRS:
            records.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    for _ in range(30):
        for u, a in PYTHON_PAIRS + SCIENCE_QA:
            records.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    for _ in range(1200):
        records.append(_make_lookup_example(rng))
    for _ in range(800):
        records.append(_make_math_or_trace_example(rng))

    print(f"Built {len(records):,} local SFT dialogues (identity, Python, science, in-context lookup, tracing).")

    # 2. Optional clean short dialogues from HuggingFaceTB/smol-smoltalk (streamed on CPU)
    if not args.offline and args.smol_limit > 0:
        try:
            from datasets import load_dataset
            print(f"Streaming up to {args.smol_limit:,} concise dialogues from HuggingFaceTB/smol-smoltalk ...")
            ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
            added = 0
            for row in ds:
                msgs = row.get("messages", [])
                clean = [m for m in msgs if m.get("role") in ("user", "assistant") and m.get("content", "").strip()]
                if len(clean) < 2 or clean[0]["role"] != "user":
                    continue
                total_chars = sum(len(m["content"]) for m in clean[:4])
                if 30 <= total_chars <= 1100:
                    records.append({"messages": clean[:4]})
                    added += 1
                    if added >= args.smol_limit:
                        break
            print(f"Added {added:,} concise SmolTalk dialogues.")
        except Exception as exc:
            print(f"Skipping SmolTalk download ({exc}); continuing with local SFT dataset.")

    rng.shuffle(records)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(records):,} dialogues ({size_mb:.2f} MB) -> {out_path}")


if __name__ == "__main__":
    main()
