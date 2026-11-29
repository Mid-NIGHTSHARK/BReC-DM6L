"""
Algorithmic Depth-Extrapolation Benchmark Generator.
Trains models on 3-4 step chains and tests zero-shot generalization on 6-10 step chains
where BReC-v1 can dial up test-time recurrence depth (R=4 -> 8 -> 12).
"""
import random
from typing import List, Tuple


def gen_mod_chain(rng: random.Random, n_steps: int, mod: int = 10) -> Tuple[str, str]:
    """Sequential state tracking: S=3; +4 *2 +7 -> 1"""
    val = rng.randint(0, mod - 1)
    parts = [f"S={val};"]
    for _ in range(n_steps):
        op = rng.choice(["+", "-", "*"])
        k = rng.randint(1, 5)
        parts.append(f"{op}{k}")
        if op == "+":
            val = (val + k) % mod
        elif op == "-":
            val = (val - k) % mod
        else:
            val = (val * k) % mod
    prompt = " ".join(parts) + " -> "
    return prompt, str(val)


def gen_multi_digit_add(rng: random.Random, n_digits: int) -> Tuple[str, str]:
    """Carry-propagation arithmetic: ADD 4829 + 7395 = 12224"""
    lo = 10 ** (n_digits - 1)
    hi = (10 ** n_digits) - 1
    a = rng.randint(lo, hi)
    b = rng.randint(lo, hi)
    return f"ADD {a} + {b} = ", str(a + b)


def gen_var_trace(rng: random.Random, n_steps: int) -> Tuple[str, str]:
    """Python-like variable aliasing/update trace: a=2; b=5; a=b+1; b=a+2; out b=8"""
    vals = {"a": rng.randint(1, 9), "b": rng.randint(1, 9), "c": rng.randint(1, 9)}
    lines = [f"a={vals['a']}; b={vals['b']}; c={vals['c']};"]
    names = ["a", "b", "c"]
    for _ in range(n_steps):
        dst = rng.choice(names)
        src = rng.choice(names)
        delta = rng.randint(1, 4)
        op = rng.choice(["+", "-"])
        vals[dst] = (vals[src] + delta) % 20 if op == "+" else (vals[src] - delta) % 20
        lines.append(f"{dst}={src}{op}{delta};")
    query = rng.choice(names)
    prompt = " ".join(lines) + f" out {query}="
    return prompt, str(vals[query])


def generate_algorithmic_corpus(
    n_samples: int,
    difficulty: str = "train",
    seed: int = 42,
) -> bytes:
    """
    Generate raw UTF-8 corpus of algorithmic puzzles.
      - difficulty='train': 3-4 reasoning hops / 3-4 digit addition
      - difficulty='ood':   6-9 reasoning hops / 6-8 digit addition
    """
    rng = random.Random(seed)
    lines: List[str] = []
    for _ in range(n_samples):
        task = rng.randint(0, 2)
        if difficulty == "train":
            steps = rng.randint(3, 4)
            digits = rng.randint(3, 4)
        else:
            steps = rng.randint(6, 9)
            digits = rng.randint(6, 8)

        if task == 0:
            p, a = gen_mod_chain(rng, steps)
        elif task == 1:
            p, a = gen_multi_digit_add(rng, digits)
        else:
            p, a = gen_var_trace(rng, steps)
        lines.append(f"{p}{a}\n")
    return "".join(lines).encode("utf-8")
