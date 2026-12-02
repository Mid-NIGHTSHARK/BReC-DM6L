from __future__ import annotations

import os
from pathlib import Path
import random
import time
from typing import Dict, Tuple

import gradio as gr
import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from brec_dm6l_torch import (
    BReCDM6L50MTorch,
    BReCDM6LTorchConfig,
    StaticBReCDM6LTorchEngine,
)

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = Path(os.environ.get("BREC_TORCH_DIR", str(HERE / "hf_brec_dm6l_50m_instruct")))
STOP_MARKER = "### End"
PAD_BYTE = 256


def _build_gpt2_unicode_to_byte() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _build_gpt2_unicode_to_byte()


def _byte_level_token_to_bytes(tok_str: str) -> bytes:
    return bytes(_U2B[ch] for ch in tok_str if ch in _U2B)


def _extract_vocab_byte_tables_standalone(tokenizer: Tokenizer, max_token_bytes: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Pure NumPy/tokenizers byte-table extractor (zero brec/mlx dependency — Linux/HF-Spaces safe)."""
    v_size = tokenizer.get_vocab_size()
    v_bytes = np.full((v_size, max_token_bytes), PAD_BYTE, dtype=np.int32)
    lens = np.ones(v_size, dtype=np.int32)
    for tid in range(v_size):
        ts = tokenizer.id_to_token(tid)
        raw = _byte_level_token_to_bytes(ts) if ts is not None else b""
        lens[tid] = max(1, len(raw))
        if len(raw) <= max_token_bytes:
            for j, b in enumerate(raw):
                v_bytes[tid, j] = b
        else:
            packed = raw[:8] + raw[-4:]
            for j, b in enumerate(packed):
                v_bytes[tid, j] = b
    return v_bytes, lens


def _find_tokenizer_path(model_dir: Path) -> Path:
    for name in ("morphchar_16384.json", "tokenizer.json"):
        p = model_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No tokenizer JSON found in {model_dir}")


def load_model_and_tokenizer(model_dir: Path):
    cfg = BReCDM6LTorchConfig.from_json(model_dir / "config.json")
    tok = Tokenizer.from_file(str(_find_tokenizer_path(model_dir)))
    vb_np, _ = _extract_vocab_byte_tables_standalone(tok, max_token_bytes=cfg.max_token_bytes)
    model = BReCDM6L50MTorch(cfg, vocab_bytes_np=vb_np)
    state = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return model, tok, device, cfg


_MODEL_CACHE = None


def _get_runtime():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = load_model_and_tokenizer(DEFAULT_MODEL_DIR)
    return _MODEL_CACHE


def format_prompt(user_msg: str) -> str:
    # Exact SFT v4 chat format (note the blank line before ### Assistant!)
    return f"### User\n{user_msg.strip()}\n\n### Assistant\n"


def _make_long_doc_preset(target_kb: int, key: str, val: str, decoy_key: str, decoy_val: str) -> str:
    rng = random.Random(target_kb * 100 + 7)
    filler = [
        "Coastal meteorological stations recorded steady barometric pressure along the western peninsula.",
        "Botanical surveys catalogued perennial grasses and mineral soils across upland watershed basins.",
        "Maritime navigation buoys transmitted routine acoustic bearings through the outer shipping channel.",
        "Archival librarians indexed regional cartography plates and nineteenth-century harbor ledgers.",
    ]
    target_bytes = target_kb * 1024 - 240
    lines = [f"[RECORD] {decoy_key} = {decoy_val}"]
    cur = len(lines[0])
    while cur < target_bytes // 2:
        s = rng.choice(filler)
        lines.append(s)
        cur += len(s) + 1
    lines.append(f"[RECORD] {key} = {val}")
    cur += len(lines[-1]) + 1
    while cur < target_bytes:
        s = rng.choice(filler)
        lines.append(s)
        cur += len(s) + 1
    return "Document:\n" + "\n".join(lines) + f"\n\nQuestion: What is the numeric value of {key}?"


PRESET_4K = _make_long_doc_preset(4, "telemetry_beacon_id", "3063", "grid_substation_key", "8412")
PRESET_16K = _make_long_doc_preset(16, "archive_vault_pin", "5818", "orbital_relay_code", "2940")
PRESET_PY = "Write a Python function `fibonacci(n)` that returns a list of the first n Fibonacci numbers."
PRESET_ARCH = "Why does BReC-DM6L use much less KV cache than a standard Transformer?"


@torch.no_grad()
def run_inference(user_msg: str, max_new_tokens: int, temperature: float):
    if not user_msg or not user_msg.strip():
        return "", "Enter a prompt or click a preset above."
    model, tok, device, cfg = _get_runtime()
    prompt = format_prompt(user_msg)
    prompt_bytes = len(prompt.encode("utf-8"))
    ids = tok.encode(prompt).ids
    n_prompt_tok = len(ids)

    cap = max(2048, ((n_prompt_tok + int(max_new_tokens) + 256) // 256) * 256)
    eng = StaticBReCDM6LTorchEngine(model, global_cap=cap)

    t0 = time.perf_counter()
    logits, state = eng.prefill(torch.tensor([ids], dtype=torch.long, device=device))
    t_prefill = (time.perf_counter() - t0) * 1000.0

    generated = []
    next_logits = logits[0, -1]
    t_dec0 = time.perf_counter()
    reply = ""
    for _ in range(int(max_new_tokens)):
        if temperature <= 1e-5:
            nxt = int(torch.argmax(next_logits).item())
        else:
            probs = torch.softmax(next_logits / float(temperature), dim=-1)
            nxt = int(torch.multinomial(probs, num_samples=1).item())
        generated.append(nxt)
        decoded = tok.decode(generated)
        if STOP_MARKER in decoded:
            reply = decoded.split(STOP_MARKER, 1)[0].strip()
            break
        next_logits = eng.decode_one(nxt, state)
    else:
        reply = tok.decode(generated).strip()

    t_dec = max(1e-6, time.perf_counter() - t_dec0)
    tok_s = len(generated) / t_dec

    # Exact FP16 KV-cache comparison at this sequence length:
    # BReC-DM6L-50M: 1 shared global KV pair (4 kv_heads * 64 head_dim) + 4 SWA-128 rings
    # Reference 12L Dense GQA-50M (d=512, 4 kv_heads, head_dim=64): 12 global KV layers
    total_seq = n_prompt_tok + len(generated)
    head_dim = cfg.d_model // cfg.n_heads
    brec_kv_kb = (
        2 * total_seq * cfg.n_kv_heads * head_dim * 2
        + 4 * 2 * min(total_seq, cfg.swa_window) * cfg.n_kv_heads * head_dim * 2
    ) / 1024.0
    dense_12l_kv_kb = (12 * 2 * total_seq * 4 * 64 * 2) / 1024.0
    savings = dense_12l_kv_kb / max(1.0, brec_kv_kb)

    stats = (
        f"**Device:** `{device}` | **Context:** `{prompt_bytes/1024:.2f} KB` (`{n_prompt_tok}` tok, `{prompt_bytes/2048:.1f}×` train window) | "
        f"**Prefill:** `{t_prefill:.1f} ms` | **Decode:** `{tok_s:.1f} tok/s` (`{len(generated)}` tok)\n\n"
        f"**FP16 KV Cache @ `{total_seq}` tok:** BReC-DM6L **`{brec_kv_kb:.1f} KB`** vs. 12L Dense 50M **`{dense_12l_kv_kb:.1f} KB`** (**`{savings:.1f}×` smaller**)"
    )
    return reply, stats


with gr.Blocks(title="BReC-DM6L-50M-Instruct — Dual-Memory Hybrid Demo") as demo:
    gr.Markdown(
        "# BReC-DM6L-50M-Instruct (Apache-2.0 Portable PyTorch Demo)\n"
        "50.61M total / 50.02M inference **Byte-Recurrent Dual-Memory Hybrid** (`FG2-GDN+` + `SWA-128` + `2× Global-NoPE SSMax-Sink` + `CharHead-16k`), "
        "pretrained on just `1.5 GB` (`~0.51B` tokens, strictly `<= 2 KB` context) on a single Mac Studio M4 Max."
    )
    with gr.Row():
        b_4k = gr.Button("4 KB Hidden Config Q&A (2× Train)")
        b_16k = gr.Button("16 KB Hidden Config Q&A (8× Train)")
        b_py = gr.Button("Python Coding Q&A")
        b_arch = gr.Button("Architecture Q&A")
    inp = gr.Textbox(label="User Prompt (Paste up to 16 KB Document + Question)", lines=8, placeholder="Click a preset above or type your prompt...")
    with gr.Row():
        max_tok = gr.Slider(16, 256, value=128, step=16, label="Max New Tokens")
        temp = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="Temperature (0 = Greedy)")
    run_btn = gr.Button("Generate", variant="primary")
    out = gr.Textbox(label="BReC-DM6L-50M-Instruct Response", lines=6)
    telemetry = gr.Markdown()

    b_4k.click(lambda: PRESET_4K, outputs=inp)
    b_16k.click(lambda: PRESET_16K, outputs=inp)
    b_py.click(lambda: PRESET_PY, outputs=inp)
    b_arch.click(lambda: PRESET_ARCH, outputs=inp)
    run_btn.click(run_inference, inputs=[inp, max_tok, temp], outputs=[out, telemetry])

if __name__ == "__main__":
    demo.launch()
