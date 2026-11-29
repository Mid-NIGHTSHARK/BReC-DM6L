"""
Balanced Micro-LLM SFT Dataset Builder (v2) for BReC-v11-Final (18M / 7M).
  - Fixes v1's 30x exact-duplicate bias and long-essay SmolTalk overload:
      * ~4,500 short, crisp dialogues (4,350 train / 150 held-out val)
      * Diverse greetings/identity, 20 Python helpers, 32 science/CS Q&As (varied phrasings)
      * 900 randomized in-context config/passkey lookups (teaches Depth-2 Global-NoPE retrieval)
      * 750 randomized 2-4 digit arithmetic & Python variable-tracing dialogues
      * Up to 2,000 concise SmolTalk turns strictly filtered to <= 180-char prompts & <= 320-char replies
"""
import argparse
import json
from pathlib import Path
import random


GREETING_PROMPTS = [
    "Hi!", "Hello!", "Hey there!", "Good morning!", "Hi, how are you?",
    "Hello, who are you?", "Who are you?", "What is your name?",
    "What can you do?", "How can you help me?", "Thanks!", "Thank you!",
]

GREETING_REPLIES = {
    "hi": [
        "Hello! I'm BReC-v11, a compact local AI running on Apple Silicon. How can I help you?",
        "Hi there! How can I help you today?",
        "Hey! What would you like to work on?",
    ],
    "who": [
        "I am BReC-v11, an 18M-parameter MorphLoop language model running locally on Apple Silicon.",
        "I'm BReC-v11, a lightweight local assistant built for short Python code, basic Q&A, and reading pasted text.",
    ],
    "do": [
        "I can write short Python functions, trace simple code, do basic arithmetic, answer introductory science questions, and read values from pasted configs.",
        "I help with concise Python snippets, simple math, basic explanations, and extracting facts from text you paste here.",
    ],
    "thanks": [
        "You're welcome! Let me know if you need anything else.",
        "Happy to help! Feel free to ask another question.",
    ],
}

PYTHON_TEMPLATES = [
    (
        ["Write a Python function to check if a number is prime.", "How do I check for a prime number in Python?"],
        "```python\ndef is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\nThis checks divisors up to the square root of `n`.",
    ),
    (
        ["Write a Python function to compute the nth Fibonacci number.", "Give me an iterative Fibonacci function in Python."],
        "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\nRuns in O(n) time and O(1) space.",
    ),
    (
        ["How do I reverse a string in Python?", "Write a Python function to reverse a string."],
        "```python\ndef reverse_string(s):\n    return s[::-1]\n```",
    ),
    (
        ["Write a Python function to check if a word is a palindrome.", "How do I test if a string is a palindrome in Python?"],
        "```python\ndef is_palindrome(text):\n    cleaned = text.lower().replace(' ', '')\n    return cleaned == cleaned[::-1]\n```",
    ),
    (
        ["Write binary search in Python.", "Show me binary search in Python."],
        "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
    ),
    (
        ["Write a Python function to compute factorial.", "How do I compute n! iteratively in Python?"],
        "```python\ndef factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n```",
    ),
    (
        ["How do I count word frequencies in Python?", "Write a function to count words in a string in Python."],
        "```python\nfrom collections import Counter\n\ndef word_counts(text):\n    return dict(Counter(text.lower().split()))\n```",
    ),
    (
        ["Write a Python function to flatten a list of lists.", "How do I flatten a 2D list in Python?"],
        "```python\ndef flatten(nested):\n    return [item for sublist in nested for item in sublist]\n```",
    ),
    (
        ["Find the maximum value in a list without using max() in Python.", "Write a Python function to get the largest number in a list."],
        "```python\ndef find_max(nums):\n    best = nums[0]\n    for x in nums[1:]:\n        if x > best:\n            best = x\n    return best\n```",
    ),
    (
        ["Remove duplicates from a list while keeping order in Python.", "Write a Python function to deduplicate a list."],
        "```python\ndef unique_ordered(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```",
    ),
    (
        ["Write a Python function to check if a number is even or odd.", "How do I check if n is even in Python?"],
        "```python\ndef is_even(n):\n    return n % 2 == 0\n```",
    ),
    (
        ["Write a Python function to compute the average of a list of numbers.", "How do I calculate the mean of a list in Python?"],
        "```python\ndef average(nums):\n    return sum(nums) / len(nums) if nums else 0.0\n```",
    ),
    (
        ["Write a Python function to count vowels in a string.", "How can I count vowels in a text in Python?"],
        "```python\ndef count_vowels(text):\n    return sum(1 for ch in text.lower() if ch in 'aeiou')\n```",
    ),
    (
        ["Write a Python function to merge two dictionaries.", "How do I merge two dicts in Python?"],
        "```python\ndef merge_dicts(a, b):\n    return {**a, **b}\n```",
    ),
    (
        ["Write a Python function to compute GCD of two numbers.", "Implement Euclid's GCD algorithm in Python."],
        "```python\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n```",
    ),
    (
        ["Write a Python function to check if two strings are anagrams.", "How do I detect anagrams in Python?"],
        "```python\ndef are_anagrams(a, b):\n    return sorted(a.lower().replace(' ', '')) == sorted(b.lower().replace(' ', ''))\n```",
    ),
    (
        ["Write a Python function to sum all digits of an integer.", "How do I sum the digits of a number in Python?"],
        "```python\ndef sum_digits(n):\n    return sum(int(d) for d in str(abs(n)))\n```",
    ),
    (
        ["Write a Python function to read lines from a text file.", "How do I read a file line by line in Python?"],
        "```python\ndef read_lines(path):\n    with open(path, 'r', encoding='utf-8') as f:\n        return [line.strip() for line in f]\n```",
    ),
    (
        ["Write a Python function to sort a list of dicts by a key.", "How do I sort dictionaries by a field in Python?"],
        "```python\ndef sort_by_key(items, key):\n    return sorted(items, key=lambda d: d[key])\n```",
    ),
    (
        ["Write a Python function to transpose a 2D matrix.", "How do I transpose a matrix in Python?"],
        "```python\ndef transpose(matrix):\n    return [list(row) for row in zip(*matrix)]\n```",
    ),
]

SCIENCE_QA = [
    ("Why is water important for the human body?", "Water helps regulate body temperature, transports nutrients and oxygen through the blood, lubricates joints, and removes waste products."),
    ("Why do humans need to drink water?", "Humans need water to stay hydrated, regulate body temperature, carry nutrients in the blood, and keep organs working properly."),
    ("What is photosynthesis?", "Photosynthesis is the process plants use to convert sunlight, water, and carbon dioxide into glucose (sugar) and oxygen."),
    ("What is the difference between RAM and storage?", "RAM is fast, temporary memory for active programs that clears when power turns off. Storage (like an SSD) is slower but keeps files permanently."),
    ("What is a CPU?", "A CPU (Central Processing Unit) is the main processor in a computer that executes instructions and coordinates calculations."),
    ("What is a GPU?", "A GPU (Graphics Processing Unit) is a specialized processor with thousands of small cores designed for parallel math like graphics and neural networks."),
    ("Why is the sky blue?", "Sunlight scatters off molecules in Earth's atmosphere, and shorter blue wavelengths scatter much more strongly than longer red wavelengths."),
    ("What is gravity?", "Gravity is the attractive force between objects with mass. It keeps planets in orbit around stars and holds us on Earth."),
    ("What is an algorithm?", "An algorithm is a clear, step-by-step set of instructions for solving a problem or completing a computation."),
    ("What is a hash map or dictionary?", "A dictionary (hash map) stores key-value pairs so you can look up, insert, or delete values in average O(1) constant time."),
    ("What is Big-O notation?", "Big-O notation describes how an algorithm's runtime or memory usage grows as the input size increases."),
    ("What is recursion?", "Recursion is a programming technique where a function solves a problem by calling itself on smaller inputs until reaching a base case."),
    ("What is a neural network?", "A neural network is a machine learning model made of layers of weighted connections that learns patterns from data."),
    ("What is the boiling point of water?", "At standard sea-level pressure, pure water boils at 100 degrees Celsius (212 degrees Fahrenheit)."),
    ("What is DNA?", "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for the growth, development, and function of living organisms."),
    ("What is an atom?", "An atom is the basic building block of matter, made of a nucleus of protons and neutrons surrounded by orbiting electrons."),
    ("What causes seasons on Earth?", "Seasons happen because Earth's axis is tilted by about 23.5 degrees, changing how directly sunlight hits each hemisphere as Earth orbits the Sun."),
    ("What is HTTP?", "HTTP (Hypertext Transfer Protocol) is the communication protocol web browsers and servers use to request and send web pages and data."),
    ("What is JSON?", "JSON (JavaScript Object Notation) is a lightweight, human-readable text format for storing and exchanging structured key-value data."),
    ("What is Git?", "Git is a version control system that tracks changes in source code so developers can branch, collaborate, and revert mistakes safely."),
    ("What is a stack in computer science?", "A stack is a Last-In, First-Out (LIFO) data structure where items are pushed onto and popped from the top."),
    ("What is a queue in computer science?", "A queue is a First-In, First-Out (FIFO) data structure where items are added at the back and removed from the front."),
    ("What is evaporation?", "Evaporation is the phase change where liquid molecules gain enough energy to escape into the air as gas or vapor."),
    ("What is mitosis?", "Mitosis is the process of cell division in which a single cell divides into two genetically identical daughter cells."),
    ("What is the speed of light?", "In a vacuum, light travels at approximately 299,792 kilometers per second (about 186,282 miles per second)."),
    ("What is electricity?", "Electricity is the flow of electric charge, usually electrons moving through a conductor like copper wire."),
    ("What is a database index?", "A database index is an auxiliary data structure (like a B-tree) that speeds up data lookups without scanning every row."),
    ("What is encryption?", "Encryption transforms readable data into ciphertext using a secret key so unauthorized parties cannot read it."),
    ("What is an API?", "An API (Application Programming Interface) is a defined set of endpoints and rules that lets two software programs communicate."),
    ("What is a compiler?", "A compiler translates source code written in a high-level programming language into machine code or bytecode that a computer can execute."),
    ("What is an operating system?", "An operating system manages computer hardware, memory, files, and processes so applications can run safely."),
    ("Tell me about your architecture.", "I use BReC-v11: a MorphLoop recurrent core with SWA-128 RoPE for local syntax, one Depth-2 Global-NoPE memory bank for long-range context, and a folded CharHead-8k vocabulary."),
]


def _make_greeting_examples(rng: random.Random, n: int = 240) -> list:
    out = []
    for _ in range(n):
        u = rng.choice(GREETING_PROMPTS)
        low = u.lower()
        if "thank" in low:
            a = rng.choice(GREETING_REPLIES["thanks"])
        elif "who" in low or "name" in low:
            a = rng.choice(GREETING_REPLIES["who"])
        elif "what can" in low or "help" in low:
            a = rng.choice(GREETING_REPLIES["do"])
        else:
            a = rng.choice(GREETING_REPLIES["hi"])
        out.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    return out


def _make_lookup_example(rng: random.Random) -> dict:
    keys = [
        "db_port", "max_retries", "timeout_sec", "batch_size", "cache_mb",
        "worker_id", "secret_code", "rate_limit", "max_conn", "api_port", "shard_id", "retry_ms",
    ]
    rng.shuffle(keys)
    chosen = keys[: rng.randint(4, 7)]
    kv = {k: str(rng.randint(2, 9999)) for k in chosen}
    target = rng.choice(chosen)

    filler = ""
    if rng.random() < 0.55:
        n_lines = rng.randint(2, 10)
        filler = "\n".join(
            f"# log {i}: status=ok latency={rng.randint(1, 50)}ms" for i in range(n_lines)
        ) + "\n"

    cfg_block = "\n".join(f"{k} = {v}" for k, v in kv.items())
    body = (cfg_block + "\n" + filler) if rng.random() < 0.5 else (filler + cfg_block)
    phrasings = [
        f"Look at the configuration below and tell me the value of {target}:\n{body}",
        f"From this config, what is {target}?\n{body}",
        f"Extract the value of `{target}` from the settings below:\n{body}",
    ]
    answers = [
        f"The value of `{target}` is {kv[target]}.",
        f"`{target}` is set to {kv[target]}.",
    ]
    return {"messages": [{"role": "user", "content": rng.choice(phrasings)}, {"role": "assistant", "content": rng.choice(answers)}]}


def _make_math_or_trace_example(rng: random.Random) -> dict:
    r = rng.random()
    if r < 0.45:
        if rng.random() < 0.25:
            a, b = rng.randint(1, 20), rng.randint(1, 20)
        else:
            a, b = rng.randint(12, 999), rng.randint(12, 999)
        u = rng.choice([f"What is {a} + {b}?", f"Calculate {a} + {b}.", f"Add {a} and {b}."])
        return {"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": f"{a} + {b} = {a + b}."}]}
    if r < 0.65:
        a = rng.randint(20, 500)
        b = rng.randint(1, a)
        return {"messages": [{"role": "user", "content": f"What is {a} - {b}?"}, {"role": "assistant", "content": f"{a} - {b} = {a - b}."}]}
    if r < 0.80:
        a, b = rng.randint(2, 15), rng.randint(2, 15)
        return {"messages": [{"role": "user", "content": f"What is {a} * {b}?"}, {"role": "assistant", "content": f"{a} * {b} = {a * b}."}]}

    a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(1, 12)
    return {
        "messages": [
            {"role": "user", "content": f"Trace this Python code and give the final value of x:\nx = {a}\ny = {b}\nx = x + y\nx = x + {c}"},
            {"role": "assistant", "content": f"`x` starts at {a}, becomes {a + b} after adding `y` ({b}), and ends at {a + b + c} after adding {c}."},
        ]
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="data/sft_v11_chat_v2")
    p.add_argument("--smol-limit", type=int, default=2000)
    p.add_argument("--val-size", type=int, default=150)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []

    # Balanced high-signal local core (~2,450 examples, NO 30x exact-duplicate collapse!)
    records.extend(_make_greeting_examples(rng, n=240))
    for _ in range(15):
        for prompts, ans in PYTHON_TEMPLATES:
            records.append({"messages": [{"role": "user", "content": rng.choice(prompts)}, {"role": "assistant", "content": ans}]})
    for _ in range(8):
        for u, a in SCIENCE_QA:
            records.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    for _ in range(900):
        records.append(_make_lookup_example(rng))
    for _ in range(750):
        records.append(_make_math_or_trace_example(rng))
    print(f"Built {len(records):,} balanced local SFT dialogues (greetings, 20 Python tasks, 32 science Q&As, 900 lookups, 750 math/trace).")

    # Strictly concise SmolTalk dialogues (<= 180 char prompt, <= 320 char reply)
    if not args.offline and args.smol_limit > 0:
        try:
            from datasets import load_dataset
            print(f"Streaming up to {args.smol_limit:,} ultra-concise SmolTalk dialogues ...")
            ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
            added = 0
            for row in ds:
                msgs = row.get("messages", [])
                clean = [m for m in msgs if m.get("role") in ("user", "assistant") and m.get("content", "").strip()]
                if len(clean) < 2 or clean[0]["role"] != "user" or clean[1]["role"] != "assistant":
                    continue
                u_txt, a_txt = clean[0]["content"].strip(), clean[1]["content"].strip()
                if 8 <= len(u_txt) <= 180 and 20 <= len(a_txt) <= 320:
                    records.append({"messages": [{"role": "user", "content": u_txt}, {"role": "assistant", "content": a_txt}]})
                    added += 1
                    if added >= args.smol_limit:
                        break
            print(f"Added {added:,} ultra-concise SmolTalk dialogues.")
        except Exception as exc:
            print(f"Skipping SmolTalk download ({exc}); continuing with local SFT dataset.")

    rng.shuffle(records)
    val_n = min(args.val_size, max(20, len(records) // 20))
    val_recs, train_recs = records[:val_n], records[val_n:]

    tr_path = out_dir / "sft_train_v2.jsonl"
    va_path = out_dir / "sft_val_v2.jsonl"
    tr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + "\n", encoding="utf-8")
    va_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + "\n", encoding="utf-8")
    print(
        f"Saved train={len(train_recs):,} ({tr_path.stat().st_size/1e6:.2f} MB) & "
        f"val={len(val_recs):,} ({va_path.stat().st_size/1e6:.2f} MB) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
