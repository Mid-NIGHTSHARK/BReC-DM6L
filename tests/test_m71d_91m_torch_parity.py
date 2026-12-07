"""Milestone 71D — Strict MLX-vs-PyTorch Parity Suite for BReC-DM6L-v2-91M (Engram-Grow, 90.47M inference params)."""
from __future__ import annotations

from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "export"))

from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine
from brec.engram_grow import build_grown_dm6l_v2_50m
from brec.morphchar import extract_vocab_byte_tables
from export.brec_dm6l_v2_torch import (
    BReCDM6LV250MTorch,
    BReCDM6LV2TorchConfig,
    StaticBReCDM6LV2TorchEngine,
)
from export.convert_mlx_v2_to_torch import convert_mlx_v2_checkpoint_to_torch

MLX_91M_INST = ROOT / "runs/m71c_91m_sftv7_1/model.safetensors"
TOK_PATH = ROOT / "data/mix_1500mb/mc16k_v1/morphchar_16384.json"


def _load_pair(tmp_path: Path, dtype: str = "float32"):
    if not MLX_91M_INST.exists() or not TOK_PATH.exists():
        pytest.skip("91M SFT v7.1 checkpoint or tokenizer missing")
    out_dir = tmp_path / f"hf_91m_{dtype}"
    convert_mlx_v2_checkpoint_to_torch(MLX_91M_INST, TOK_PATH, out_dir, dtype=dtype, name="brec-dm6l-v2-91m-instruct")

    tok = Tokenizer.from_file(str(TOK_PATH))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    mlx_m, _ = build_grown_dm6l_v2_50m(vb_np, seq_len=704, vocab_size=16384, engram_d_emb_head_total=192)
    mlx_m.load_weights(str(MLX_91M_INST))
    if dtype == "bfloat16":
        mlx_m.set_dtype(mx.bfloat16)
    mx.eval(mlx_m.parameters())

    cfg = BReCDM6LV2TorchConfig.from_json(out_dir / "config.json")
    assert cfg.engram_d_emb_head == 96, f"Expected engram_d_emb_head=96, got {cfg.engram_d_emb_head}"
    th_m = BReCDM6LV250MTorch(cfg, vocab_bytes_np=vb_np)
    state = load_file(str(out_dir / "model.safetensors"))
    missing, unexpected = th_m.load_state_dict(state, strict=True)
    if dtype == "bfloat16":
        th_m = th_m.to(torch.bfloat16)
    th_m.eval()
    return tok, mlx_m, th_m, missing, unexpected


def test_1_91m_param_count_and_strict_load(tmp_path: Path):
    _, _, th_m, missing, unexpected = _load_pair(tmp_path, dtype="float32")
    assert not missing and not unexpected
    n_params = sum(p.numel() for p in th_m.parameters())
    print(f"\n  [91M Params] {n_params:,} (0 missing, 0 unexpected)")
    assert n_params == 90_471_761, f"Expected 90,471,761 inference params, got {n_params}"


def test_2_91m_mlx_vs_torch_fp32_forward_parity(tmp_path: Path):
    tok, mlx_m, th_m, _, _ = _load_pair(tmp_path, dtype="float32")
    prompt = "### User\nDocument:\n[RECORD] orbital_relay_code = 1184\n\nQuestion: What is the numeric value of orbital_relay_code?\n\n### Assistant\n"
    ids = tok.encode(prompt).ids
    mx_logits = np.array(mlx_m(mx.array([ids], dtype=mx.int32)).astype(mx.float32))
    with torch.no_grad():
        th_logits = th_m(torch.tensor([ids], dtype=torch.long)).float().cpu().numpy()
    diff = np.abs(mx_logits - th_logits)
    max_d, mean_d = float(diff.max()), float(diff.mean())
    print(f"\n  [91M FP32 Forward Parity] max_abs_diff={max_d:.6e} | mean_abs_diff={mean_d:.6e}")
    assert max_d < 5e-4 and mean_d < 5e-5


def test_3_91m_torch_static_engine_prefill_decode_parity(tmp_path: Path):
    tok, _, th_m, _, _ = _load_pair(tmp_path, dtype="float32")
    prompt = "### User\nDocument:\n[RECORD] grid_substation_key = 7461\n\nQuestion: What is the numeric value of grid_substation_key?\n\n### Assistant\nThe numeric value of grid_substation_key is 7461."
    ids = tok.encode(prompt).ids
    split = len(ids) - 5
    with torch.no_grad():
        full_logits = th_m(torch.tensor([ids], dtype=torch.long))[0]
        eng = StaticBReCDM6LV2TorchEngine(th_m, global_cap=512)
        p_logits, st = eng.prefill(torch.tensor([ids[:split]], dtype=torch.long))
        step_logits = [p_logits[0, -1]]
        for t in range(split, len(ids) - 1):
            step_logits.append(eng.decode_one(ids[t], st))
        stacked = torch.stack(step_logits, dim=0)
        ref = full_logits[split - 1 : len(ids) - 1]
        max_d = float((stacked - ref).abs().max().item())
    print(f"\n  [91M StaticEngine Parity] max_abs_diff={max_d:.6e} | 8K_KV={eng.live_kv_fp16_kb(2800)} KB")
    assert max_d < 2e-4


def test_4_91m_bf16_greedy_generation_parity(tmp_path: Path):
    tok, mlx_m, th_m, _, _ = _load_pair(tmp_path, dtype="bfloat16")
    prompt = "### User\nDocument:\n[RECORD] orbital_relay_code = 1184\n\nQuestion: What is the numeric value of orbital_relay_code?\n\n### Assistant\n"
    ids = tok.encode(prompt).ids

    mx_eng = build_dm6l_v2_50m_engine(mlx_m, global_cap=512)
    mx_l, mx_st = mx_eng.prefill(mx.array([ids], dtype=mx.int32))
    mx_nxt = int(mx.argmax(mx_l[0, -1]).item())
    mx_gen = [mx_nxt]
    for _ in range(15):
        mx_nxt = int(mx.argmax(mx_eng.decode_one(mx_nxt, mx_st)).item())
        mx_gen.append(mx_nxt)

    th_eng = StaticBReCDM6LV2TorchEngine(th_m, global_cap=512)
    with torch.no_grad():
        th_l, th_st = th_eng.prefill(torch.tensor([ids], dtype=torch.long))
        th_nxt = int(torch.argmax(th_l[0, -1]).item())
        th_gen = [th_nxt]
        for _ in range(15):
            th_nxt = int(torch.argmax(th_eng.decode_one(th_nxt, th_st)).item())
            th_gen.append(th_nxt)

    print(f"\n  [91M BF16 Greedy 16-tok] exact={mx_gen == th_gen} | text={tok.decode(th_gen)!r}")
    assert mx_gen == th_gen, f"Mismatch: mlx={tok.decode(mx_gen)!r} vs torch={tok.decode(th_gen)!r}"
