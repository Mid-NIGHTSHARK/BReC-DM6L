from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from brec.brec_dm6l_50m import StaticBReCDM6LEngine, build_dm6l_50m_model
from brec.morphchar import extract_vocab_byte_tables
from export.brec_dm6l_torch import (
    BReCDM6L50MTorch,
    BReCDM6LTorchConfig,
    StaticBReCDM6LTorchEngine,
)
from export.convert_mlx_to_torch import convert_mlx_checkpoint_to_torch

MLX_CKPT = ROOT / "runs/m25_overnight/28_brec_dm6l_50m_sftv4/model.safetensors"
TOK_PATH = ROOT / "data/mix_1500mb/mc16k_v1/morphchar_16384.json"


def _build_mlx_and_torch(tmp_path: Path):
    if not MLX_CKPT.exists() or not TOK_PATH.exists():
        pytest.skip("50M SFT v4 checkpoint or tokenizer not present on disk")
    out_dir = tmp_path / "hf_export"
    convert_mlx_checkpoint_to_torch(MLX_CKPT, TOK_PATH, out_dir, dtype="float32")

    tok = Tokenizer.from_file(str(TOK_PATH))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    mlx_model, _ = build_dm6l_50m_model(vb_np, seq_len=704, vocab_size=16384, use_checkpoint=False)
    mlx_model.load_weights(str(MLX_CKPT))
    mx.eval(mlx_model.parameters())

    cfg = BReCDM6LTorchConfig.from_json(out_dir / "config.json")
    torch_model = BReCDM6L50MTorch(cfg, vocab_bytes_np=vb_np)
    from safetensors.torch import load_file

    state = load_file(str(out_dir / "model.safetensors"))
    missing, unexpected = torch_model.load_state_dict(state, strict=True)
    torch_model.eval()
    return tok, mlx_model, torch_model, missing, unexpected


def test_m52_param_count_and_state_dict_keys(tmp_path: Path):
    _, _, torch_model, missing, unexpected = _build_mlx_and_torch(tmp_path)
    assert len(missing) == 0, f"Missing keys: {missing}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    n_params = sum(p.numel() for p in torch_model.parameters())
    assert n_params == 50_019_169, f"Expected 50,019,169 params, got {n_params}"


def test_m52_mlx_vs_torch_forward_logit_parity(tmp_path: Path):
    tok, mlx_model, torch_model, _, _ = _build_mlx_and_torch(tmp_path)
    prompt = "### User\nExplain why BReC-DM6L achieves 100% 32KB retrieval.\n\n### Assistant\n"
    ids = tok.encode(prompt).ids
    mx_ids = mx.array([ids], dtype=mx.int32)
    th_ids = torch.tensor([ids], dtype=torch.long)

    mx_logits = np.array(mlx_model(mx_ids).astype(mx.float32))
    with torch.no_grad():
        th_logits = torch_model(th_ids).cpu().numpy()

    diff = np.abs(mx_logits - th_logits)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    print(f"\n  [Forward Logit Parity] max_abs_diff={max_diff:.6e}, mean_abs_diff={mean_diff:.6e}")
    assert max_diff < 2e-3, f"max_abs_diff={max_diff:.6f} >= 2e-3"
    assert mean_diff < 2e-4, f"mean_abs_diff={mean_diff:.6f} >= 2e-4"


def test_m52_torch_static_engine_prefill_decode_parity(tmp_path: Path):
    tok, _, torch_model, _, _ = _build_mlx_and_torch(tmp_path)
    prompt = "### User\nWhat is the capital of France?\n\n### Assistant\nParis is the capital."
    ids = tok.encode(prompt).ids
    split = len(ids) - 4

    with torch.no_grad():
        full_logits = torch_model(torch.tensor([ids], dtype=torch.long))[0]

        eng = StaticBReCDM6LTorchEngine(torch_model, global_cap=512)
        logits_p, state = eng.prefill(torch.tensor([ids[:split]], dtype=torch.long))
        step_logits = [logits_p[0, -1]]
        for t in ids[split:-1]:
            step_logits.append(eng.decode_one(int(t), state))
        engine_tail = torch.stack(step_logits, dim=0)

    max_diff = float((full_logits[split - 1 : -1] - engine_tail).abs().max().item())
    print(f"\n  [Static Engine Prefill+Decode Parity] max_abs_diff={max_diff:.6e}")
    assert max_diff < 1e-4, f"Engine prefill+decode parity diff={max_diff:.6f} >= 1e-4"


def test_m52_greedy_generation_parity(tmp_path: Path):
    tok, mlx_model, torch_model, _, _ = _build_mlx_and_torch(tmp_path)
    prompt = "### User\nWrite a Python function to add two numbers.\n\n### Assistant\n"
    ids = tok.encode(prompt).ids

    mx_eng = StaticBReCDM6LEngine(mlx_model, global_cap=1024)
    mx_logits, mx_state = mx_eng.prefill(mx.array([ids], dtype=mx.int32))
    mx_next = int(mx.argmax(mx_logits[0, -1]).item())
    mx_gen = [mx_next]
    for _ in range(15):
        l = mx_eng.decode_one(mx_next, mx_state)
        mx_next = int(mx.argmax(l).item())
        mx_gen.append(mx_next)

    th_eng = StaticBReCDM6LTorchEngine(torch_model, global_cap=1024)
    with torch.no_grad():
        th_logits, th_state = th_eng.prefill(torch.tensor([ids], dtype=torch.long))
        th_next = int(torch.argmax(th_logits[0, -1]).item())
        th_gen = [th_next]
        for _ in range(15):
            l = th_eng.decode_one(th_next, th_state)
            th_next = int(torch.argmax(l).item())
            th_gen.append(th_next)

    decoded = tok.decode(th_gen)
    print(f"\n  [Greedy Generation Parity] 16/16 tokens match | decoded={decoded!r}")
    assert mx_gen == th_gen, f"Greedy token mismatch:\nMLX:   {mx_gen}\nTorch: {th_gen}"


def test_m52_standalone_byte_table_matches_mlx_exact():
    if not TOK_PATH.exists():
        pytest.skip("Tokenizer not present on disk")
    from unittest.mock import MagicMock, patch

    sys.path.insert(0, str(ROOT / "export"))
    with patch.dict(sys.modules, {"gradio": MagicMock()}):
        from app import _extract_vocab_byte_tables_standalone

    tok = Tokenizer.from_file(str(TOK_PATH))
    vb_mlx, lens_mlx = extract_vocab_byte_tables(tok, max_token_bytes=16)
    vb_std, lens_std = _extract_vocab_byte_tables_standalone(tok, max_token_bytes=16)
    assert np.array_equal(vb_mlx, vb_std), "vocab_bytes mismatch between brec.morphchar and export/app.py"
    assert np.array_equal(lens_mlx, lens_std), "token_lens mismatch between brec.morphchar and export/app.py"
    print(f"\n  [Standalone Byte Table Parity] exact np.array_equal on shape={vb_std.shape}")
