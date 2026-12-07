import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from safetensors import safe_open
from safetensors.torch import save_file as torch_save_file
import torch
from tokenizers import Tokenizer

from brec.morphchar import extract_vocab_byte_tables
from export.brec_dm6l_v2_torch import BReCDM6LV250MTorch, BReCDM6LV2TorchConfig


def convert_mlx_v2_checkpoint_to_torch(
    mlx_ckpt: Path,
    tokenizer_path: Path,
    out_dir: Path,
    dtype: str = "bfloat16",
    name: str = "brec-dm6l-v2-50m",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_path))
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)

    mlx_tensors = {}
    with safe_open(str(mlx_ckpt), framework="pt", device="cpu") as f:
        for k in f.keys():
            mlx_tensors[k] = f.get_tensor(k)

    # Auto-detect Engram width per head from checkpoint (24 for 61M, 96 for 91M Engram-Grow)
    eng_d = (
        int(mlx_tensors["engram_g2.engram_emb_table.weight"].shape[1])
        if "engram_g2.engram_emb_table.weight" in mlx_tensors
        else 24
    )
    cfg = BReCDM6LV2TorchConfig(name=name, vocab_size=tok.get_vocab_size(), engram_d_emb_head=eng_d)
    pt_model = BReCDM6LV250MTorch(cfg, vocab_bytes_np=vb_np)
    pt_sd = pt_model.state_dict()

    new_sd, missing = {}, []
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
    save_sd = {k: (v.contiguous() if k == "_vocab_bytes" else new_sd[k].contiguous()) for k, v in pt_model.state_dict().items()}
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch_save_file(save_sd, str(out_dir / "model.safetensors"))
    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")
    shutil.copy2(Path(__file__).resolve().parent / "brec_dm6l_v2_torch.py", out_dir / "brec_dm6l_v2_torch.py")
    size_mb = (out_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Exported PyTorch {name} ({sum(p.numel() for p in pt_model.parameters()):,} params, eng_d={eng_d}, {dtype}, {size_mb:.1f} MB) -> {out_dir}")
    return out_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mlx-ckpt", type=str, required=True)
    p.add_argument("--tokenizer", type=str, default="data/mix_1500mb/mc16k_v1/morphchar_16384.json")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--name", type=str, default="brec-dm6l-v2-50m")
    args = p.parse_args()
    convert_mlx_v2_checkpoint_to_torch(Path(args.mlx_ckpt), Path(args.tokenizer), Path(args.out_dir), dtype=args.dtype, name=args.name)


if __name__ == "__main__":
    main()
