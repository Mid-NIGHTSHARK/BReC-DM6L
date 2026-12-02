from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Tuple

import gradio as gr
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from export.brec_dm6l_torch import (
    BReCDM6L50MTorch,
    BReCDM6LTorchConfig,
    StaticBReCDM6LTorchEngine,
)

DEFAULT_MODEL_DIR = Path(
    os.environ.get("BREC_TORCH_DIR", str(ROOT / "export/hf_brec_dm6l_50m_instruct"))
)
STOP_MARKER = "### End"


def load_model_and_tokenizer(model_dir: Path):
    cfg = BReCDM6LTorchConfig.from_json(model_dir / "config.json")
    tok = Tokenizer.from_file(str(model_dir / "morphchar_16384.json"))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    model = BReCDM6L50MTorch(cfg, vocab_bytes_np=vb_np)
    state = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, tok, device


_MODEL, _TOK, _DEVICE = load_model_and_tokenizer(DEFAULT_MODEL_DIR)


def format_prompt(user_msg: str) -> str:
    return f"### User\n{user_msg.strip()}\n### Assistant\n"


@torch.no_grad()
def generate_reply(
    user_msg: str,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
) -> str:
    prompt = format_prompt(user_msg)
    ids = _TOK.encode(prompt).ids
    eng = StaticBReCDM6LTorchEngine(_MODEL, global_cap=16384)
    logits, state = eng.prefill(torch.tensor([ids], dtype=torch.long, device=_DEVICE))

    generated: List[int] = []
    next_logits = logits[0, -1]
    for _ in range(int(max_new_tokens)):
        if temperature <= 1e-5:
            nxt = int(torch.argmax(next_logits).item())
        else:
            probs = torch.softmax(next_logits / float(temperature), dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(nxt)
        decoded = _TOK.decode(generated)
        if STOP_MARKER in decoded:
            return decoded.split(STOP_MARKER, 1)[0].strip()
        next_logits = eng.decode_one(nxt, state)
    return _TOK.decode(generated).strip()


def chat_fn(message: str, history: List[Tuple[str, str]], max_tokens: int, temperature: float):
    reply = generate_reply(message, max_new_tokens=max_tokens, temperature=temperature)
    return reply


EXAMPLES = [
    ["Record: alpha-42-zeta.\nQuestion: What is the exact code?"],
    ["Write a Python function `fib(n)` that returns the n-th Fibonacci number."],
    ["Explain how BReC-DM6L combines FG2-GDN+ with SWA-128 and Global-NoPE."],
]

demo = gr.ChatInterface(
    fn=chat_fn,
    title="BReC-DM6L-50M-Instruct (PyTorch Portable Demo)",
    description=(
        "50.61M-parameter Byte-Recurrent Dual-Memory Hybrid (FG2-GDN+ + SWA-128 + "
        "Global-NoPE SSMax-Sink + CharHead-16k), trained on 1.5 GB and SFT v4."
    ),
    examples=[[ex[0], 160, 0.0] for ex in EXAMPLES],
    additional_inputs=[
        gr.Slider(32, 512, value=160, step=16, label="Max New Tokens"),
        gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Temperature (0 = Greedy)"),
    ],
)

if __name__ == "__main__":
    demo.launch()
