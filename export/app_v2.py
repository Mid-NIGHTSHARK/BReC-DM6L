from __future__ import annotations

import os
from pathlib import Path
import random
import time
from typing import Dict, Tuple

import gradio as gr
from huggingface_hub import snapshot_download
import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from brec_dm6l_v2_torch import (
    BReCDM6LV250MTorch,
    BReCDM6LV2TorchConfig,
    StaticBReCDM6LV2TorchEngine,
)

HERE = Path(__file__).resolve().parent
LOCAL_DEFAULT_DIR = HERE / "hf_brec_dm6l_v2_50m_instruct"
HF_REPO_ID = os.environ.get("BREC_V2_HF_REPO", os.environ.get("BREC_V2_REPO", "Midnightshark/BReC-DM6L-v2-50M-Instruct"))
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


def _extract_vocab_byte_tables_standalone(tokenizer: Tokenizer, max_token_bytes: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    v_size = tokenizer.get_vocab_size()
    v_bytes = np.full((v_size, max_token_bytes), PAD_BYTE, dtype=np.int32)
    lens = np.ones(v_size, dtype=np.int32)
    for tid in range(v_size):
        ts = tokenizer.id_to_token(tid)
        raw = bytes(_U2B[ch] for ch in ts if ch in _U2B) if ts is not None else b""
        lens[tid] = max(1, len(raw))
        if len(raw) <= max_token_bytes:
            for j, b in enumerate(raw):
                v_bytes[tid, j] = b
        else:
            packed = raw[:8] + raw[-4:]
            for j, b in enumerate(packed):
                v_bytes[tid, j] = b
    return v_bytes, lens


def _resolve_model_dir() -> Path:
    env_dir = os.environ.get("BREC_V2_TORCH_DIR", "").strip()
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)
    if (LOCAL_DEFAULT_DIR / "model.safetensors").exists():
        return LOCAL_DEFAULT_DIR
    return Path(
        snapshot_download(
            repo_id=HF_REPO_ID,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json"],
        )
    )


def _load_engine():
    model_dir = _resolve_model_dir()
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    cfg = BReCDM6LV2TorchConfig.from_json(model_dir / "config.json")
    vb_np, _ = _extract_vocab_byte_tables_standalone(tok, max_token_bytes=cfg.max_token_bytes)
    model = BReCDM6LV250MTorch(cfg, vocab_bytes_np=vb_np)
    state = load_file(str(model_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.eval()
    return tok, StaticBReCDM6LV2TorchEngine(model, global_cap=13312), str(device)


_CACHE = None


def _get_engine():
    global _CACHE
    if _CACHE is None:
        _CACHE = _load_engine()
    return _CACHE


def make_doc_preset(target_kb: int) -> str:
    rng = random.Random(6300 + target_kb)
    decoy_v = str(rng.randint(1000, 9999))
    target_v = str(rng.randint(1000, 9999))
    while target_v == decoy_v:
        target_v = str(rng.randint(1000, 9999))
    filler = [
        "Coastal meteorological stations recorded steady barometric pressure along the western peninsula.",
        "Botanical surveys catalogued perennial grasses and mineral soils across upland watershed basins.",
        "Maritime navigation buoys transmitted routine acoustic bearings through the outer shipping channel.",
        "Archival librarians indexed regional cartography plates and nineteenth-century harbor ledgers.",
    ]
    lines = [f"[RECORD] archive_vault_pin = {decoy_v}"]
    cur = len(lines[0])
    half = max(250, (target_kb * 1024 - 260) // 2)
    while cur < half:
        s = rng.choice(filler)
        lines.append(s)
        cur += len(s) + 1
    lines.append(f"[RECORD] orbital_relay_code = {target_v}")
    cur += len(lines[-1]) + 1
    while cur < target_kb * 1024 - 200:
        s = rng.choice(filler)
        lines.append(s)
        cur += len(s) + 1
    return "Document:\n" + "\n".join(lines) + "\n\nQuestion: What is the numeric value of orbital_relay_code?"


def run_prompt(user_prompt: str, max_new_tokens: int = 96):
    if not user_prompt.strip():
        return "", "Enter a prompt or click a 4 KB / 16 KB / 32 KB preset."
    tok, eng, dev = _get_engine()
    formatted = f"### User\n{user_prompt.strip()}\n\n### Assistant\n"
    ids = tok.encode(formatted).ids
    if len(ids) > eng.cap - 8:
        return "", f"Prompt too long ({len(ids)} tokens > cap {eng.cap})."
    t0 = time.perf_counter()
    logits, st = eng.prefill(torch.tensor([ids], dtype=torch.long))
    t_pre = (time.perf_counter() - t0) * 1000.0
    nxt = int(torch.argmax(logits[0, -1, :]).item())
    out_ids = [nxt]
    t1 = time.perf_counter()
    for _ in range(int(max_new_tokens) - 1):
        txt = tok.decode(out_ids)
        if STOP_MARKER in txt:
            break
        logits_1 = eng.decode_one(nxt, st)
        nxt = int(torch.argmax(logits_1).item())
        out_ids.append(nxt)
    dt = max(1e-6, time.perf_counter() - t1)
    ans = tok.decode(out_ids).split(STOP_MARKER)[0].strip()
    kv_kb = eng.live_kv_fp16_kb(len(ids) + len(out_ids))
    stats = (
        f"Device: `{dev}` | Prompt: `{len(ids)}` tok (`{len(user_prompt.encode('utf-8'))/1024:.1f} KB`) | "
        f"Generated: `{len(out_ids)}` tok (`{len(out_ids)/dt:.1f} tok/s`) | "
        f"Prefill: `{t_pre:.0f} ms` | **Live Dual-Memory KV: `{kv_kb:.1f} KB`**"
    )
    return ans, stats


with gr.Blocks(title="BReC-DM6L-v2-50M-Instruct — 32 KB Zero-Shot Retrieval Demo") as demo:
    gr.Markdown(
        "## BReC-DM6L-v2-50M-Instruct (`61.0M` Total / `51.6M` Active, Apache-2.0)\n"
        "Trained strictly on **`<= 2 KB`** context — **`100%` Distractor Needle (`1K–32K`)** and **`81.2%` `32 KB` Document Q&A** with **`~2.24 MB` 8K KV**."
    )
    with gr.Row():
        b4 = gr.Button("Load 4 KB Preset (2x Train)")
        b16 = gr.Button("Load 16 KB Preset (8x Train)")
        b32 = gr.Button("Load 32 KB Preset (16x Train)")
        bkv = gr.Button("Ask: Why 6.45x Less KV?")
    inp = gr.Textbox(lines=10, label="Prompt / Document + Question")
    toks = gr.Slider(16, 160, value=64, step=8, label="Max New Tokens")
    run_btn = gr.Button("Generate", variant="primary")
    out = gr.Textbox(lines=5, label="BReC-DM6L-v2-50M-Instruct Response")
    tel = gr.Markdown()

    b4.click(lambda: make_doc_preset(4), outputs=inp)
    b16.click(lambda: make_doc_preset(16), outputs=inp)
    b32.click(lambda: make_doc_preset(32), outputs=inp)
    bkv.click(lambda: "Why does BReC-DM6L use much less KV cache than a standard Transformer?", outputs=inp)
    run_btn.click(run_prompt, inputs=[inp, toks], outputs=[out, tel])


if __name__ == "__main__":
    demo.launch()
