"""
Converts an MLX BReC-DM6L-50M checkpoint (model.safetensors + morphchar_16384.json) into a
clean Hugging Face-ready directory containing:
  - config.json
  - model.safetensors (PyTorch state_dict with _vocab_bytes buffer)
  - tokenizer.json
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file as torch_save_file
import torch
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from export.brec_dm6l_torch import BReCDM6L50MTorch, BReCDM6LTorchConfig


def convert_mlx_checkpoint_to_torch(
    mlx_ckpt: Path,
    tokenizer_path: Path,
    out_dir: Path,
    dtype: str = "float32",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)

    cfg = BReCDM6LTorchConfig(vocab_size=tok.get_vocab_size())
    pt_model = BReCDM6L50MTorch(cfg, vocab_bytes_np=vb_np)
    pt_sd = pt_model.state_dict()

    mlx_tensors = {}
    with safe_open(str(mlx_ckpt), framework="pt", device="cpu") as f:
        for k in f.keys():
            mlx_tensors[k] = f.get_tensor(k)

    # Filter out training-only mtp_heads.* keys from MLX checkpoint
    new_sd = {}
    missing = []
    for k, v_target in pt_sd.items():
        if k == "_vocab_bytes":
            new_sd[k] = v_target
            continue
        if k not in mlx_tensors:
            missing.append(k)
            continue
        t = mlx_tensors[k]
        assert tuple(t.shape) == tuple(v_target.shape), f"Shape mismatch for {k}: {t.shape} vs {v_target.shape}"
        if dtype == "bfloat16":
            new_sd[k] = t.to(torch.bfloat16)
        elif dtype == "float16":
            new_sd[k] = t.to(torch.float16)
        else:
            new_sd[k] = t.to(torch.float32)

    assert not missing, f"Missing keys in MLX checkpoint: {missing}"
    pt_model.load_state_dict(new_sd, strict=True)

    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch_save_file(pt_model.state_dict(), str(out_dir / "model.safetensors"))
    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")
    print(f"Exported PyTorch BReC-DM6L-50M ({sum(p.numel() for p in pt_model.parameters()):,} params) -> {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mlx-ckpt", type=str, default="runs/m25_overnight/28_brec_dm6l_50m_sftv4/model.safetensors")
    p.add_argument("--tokenizer", type=str, default="data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    p.add_argument("--out-dir", type=str, default="export/hf_brec_dm6l_50m_instruct")
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16", "float16"])
    args = p.parse_args()
    convert_mlx_checkpoint_to_torch(Path(args.mlx_ckpt), Path(args.tokenizer), Path(args.out_dir), dtype=args.dtype)


if __name__ == "__main__":
    main()
