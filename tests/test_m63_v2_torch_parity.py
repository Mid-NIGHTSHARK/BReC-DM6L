from __future__ import annotations

from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
import pytest
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "export"))

from brec.brec_dm6l_v2_50m import build_dm6l_v2_50m_engine, build_dm6l_v2_50m_model
from brec.morphchar import extract_vocab_byte_tables
from export.app_v2 import _extract_vocab_byte_tables_standalone
from export.brec_dm6l_v2_torch import (
    BReCDM6LV250MTorch,
    BReCDM6LV2TorchConfig,
    StaticBReCDM6LV2TorchEngine,
)
from export.convert_mlx_v2_to_torch import convert_mlx_v2_checkpoint_to_torch

MLX_CKPT = ROOT / "runs/m25_overnight/44_brec_dm6l_v2_50m_sftv5/model.safetensors"
TOK_PATH = ROOT / "data/mix_1500mb/mc16k_v1/morphchar_16384.json"


def _build_mlx_and_torch(tmp_path: Path, dtype: str = "float32"):
    if not MLX_CKPT.exists() or not TOK_PATH.exists():
        pytest.skip("50M-v2 SFT v5 checkpoint or tokenizer not present on disk")
    out_dir = tmp_path / f"hf_v2_{dtype}"
    convert_mlx_v2_checkpoint_to_torch(MLX_CKPT, TOK_PATH, out_dir, dtype=dtype)

    tok = Tokenizer.from_file(str(TOK_PATH))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    mlx_model, _ = build_dm6l_v2_50m_model(vb_np, seq_len=704, vocab_size=16384, use_checkpoint=False)
    mlx_model.load_weights(str(MLX_CKPT))
    if dtype == "bfloat16":
        mlx_model.set_dtype(mx.bfloat16)
    mx.eval(mlx_model.parameters())

    cfg = BReCDM6LV2TorchConfig.from_json(out_dir / "config.json")
    torch_model = BReCDM6LV250MTorch(cfg, vocab_bytes_np=vb_np)
    state = load_file(str(out_dir / "model.safetensors"))
    missing, unexpected = torch_model.load_state_dict(state, strict=True)
    torch_model.eval()
    return tok, mlx_model, torch_model, missing, unexpected


def test_1_m63_v2_param_count_and_state_dict_keys(tmp_path: Path):
    _, _, torch_model, missing, unexpected = _build_mlx_and_torch(tmp_path, dtype="float32")
    assert len(missing) == 0 and len(unexpected) == 0
    n_params = sum(p.numel() for p in torch_model.parameters())
    print(f"\n  [M63 Params] {n_params:,} (0 missing, 0 unexpected)")
    assert n_params == 60_426_449


def test_2_m63_v2_mlx_vs_torch_forward_logit_parity(tmp_path: Path):
    tok, mlx_model, torch_model, _, _ = _build_mlx_and_torch(tmp_path, dtype="float32")
    prompt = "### User\nDocument:\n[RECORD] orbital_relay_code = 1184\n\nQuestion: What is orbital_relay_code?\n\n### Assistant\n"
    ids = tok.encode(prompt).ids
    mx_logits = np.array(mlx_model(mx.array([ids], dtype=mx.int32)).astype(mx.float32))
    with torch.no_grad():
        th_logits = torch_model(torch.tensor([ids], dtype=torch.long)).cpu().numpy()
    diff = np.abs(mx_logits - th_logits)
    max_diff, mean_diff = float(diff.max()), float(diff.mean())
    print(f"\n  [M63 Forward Parity FP32] max_abs_diff={max_diff:.6e} | mean_abs_diff={mean_diff:.6e}")
    assert max_diff < 2e-3 and mean_diff < 2e-4


def test_3_m63_v2_torch_static_engine_prefill_decode_parity(tmp_path: Path):
    tok, _, torch_model, _, _ = _build_mlx_and_torch(tmp_path, dtype="float32")
    prompt = "### User\nWhy does BReC-DM6L use less KV cache?\n\n### Assistant\nBecause only 2 of its 6 layers maintain global KV caches."
    ids = tok.encode(prompt).ids
    split = len(ids) - 6
    with torch.no_grad():
        full = torch_model(torch.tensor([ids], dtype=torch.long))[0]
        eng = StaticBReCDM6LV2TorchEngine(torch_model, global_cap=256)
        lp, st = eng.prefill(torch.tensor([ids[:split]], dtype=torch.long))
        max_diff = float(torch.max(torch.abs(lp[0, -1, :] - full[split - 1, :])).item())
        for t in range(split, len(ids)):
            lt = eng.decode_one(ids[t], st)
            max_diff = max(max_diff, float(torch.max(torch.abs(lt - full[t, :])).item()))
    print(f"\n  [M63 StaticEngine Parity] max_abs_diff={max_diff:.6e} | kv_kb={eng.live_kv_fp16_kb(len(ids)):.2f}")
    assert max_diff < 2e-4


def test_4_m63_v2_greedy_generation_parity_and_bf16_export(tmp_path: Path):
    tok, mlx_model, torch_model, _, _ = _build_mlx_and_torch(tmp_path, dtype="bfloat16")
    prompt = (
        "### User\nDocument:\n[RECORD] archive_vault_pin = 9321\n"
        "Coastal meteorological stations recorded steady barometric pressure along the western peninsula.\n"
        "[RECORD] orbital_relay_code = 1184\n\n"
        "Question: What is the numeric value of orbital_relay_code?\n\n### Assistant\n"
    )
    ids = tok.encode(prompt).ids
    mx_eng = build_dm6l_v2_50m_engine(mlx_model, global_cap=512)
    th_eng = StaticBReCDM6LV2TorchEngine(torch_model, global_cap=512)

    mx_lp, mx_st = mx_eng.prefill(mx.array([ids], dtype=mx.int32))
    th_lp, th_st = th_eng.prefill(torch.tensor([ids], dtype=torch.long))
    mx_tok = int(mx.argmax(mx_lp[0, -1, :]).item())
    th_tok = int(torch.argmax(th_lp[0, -1, :]).item())
    mx_out, th_out = [mx_tok], [th_tok]
    for _ in range(15):
        mx_tok = int(mx.argmax(mx_eng.decode_one(mx_tok, mx_st)).item())
        th_tok = int(torch.argmax(th_eng.decode_one(th_tok, th_st)).item())
        mx_out.append(mx_tok)
        th_out.append(th_tok)
    print(f"\n  [M63 Greedy 16-tok Parity (bf16 ckpt)] exact={mx_out == th_out} | text={tok.decode(th_out)!r}")
    assert mx_out == th_out and "1184" in tok.decode(th_out)


def test_5_m63_v2_standalone_byte_table_matches_mlx_exact():
    if not TOK_PATH.exists():
        pytest.skip("Tokenizer missing")
    tok = Tokenizer.from_file(str(TOK_PATH))
    vb_mlx, ln_mlx = extract_vocab_byte_tables(tok, max_token_bytes=16)
    vb_sa, ln_sa = _extract_vocab_byte_tables_standalone(tok, max_token_bytes=16)
    assert np.array_equal(vb_mlx, vb_sa) and np.array_equal(ln_mlx, ln_sa)
