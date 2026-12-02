"""
Milestone 53 — Publish BReC-DM6L-50M (Base), BReC-DM6L-50M-Instruct, and Live Gradio Space
under Apache-2.0 to Hugging Face (Midnightshark). Uses existing HF_TOKEN / cached auth without printing secrets.
"""
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "export/hf_brec_dm6l_50m_base"
INST_DIR = ROOT / "export/hf_brec_dm6l_50m_instruct"
TORCH_MODEL_FILE = ROOT / "export/brec_dm6l_torch.py"
APP_FILE = ROOT / "export/app.py"
REQ_FILE = ROOT / "export/requirements.txt"

BASE_CARD = """---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-generation
tags:
  - dual-memory
  - gated-deltanet
  - nope
  - long-context
  - hybrid-transformer
  - brec
---

# BReC-DM6L-50M (`v0.16.0-50m-flagship`)

**`BReC-DM6L-50M`** (`50,610,529` total training parameters; `50,019,169` inference parameters excluding the training-only auxiliary MTP head) is a 6-layer **Byte-Recurrent Dual-Memory Hybrid** language model pretrained single-pass on **`1,500 MB`** (`~0.51B` tokens, strictly `<= 2 KB` context window) on a single Apple Mac Studio M4 Max.

- **GitHub Repository:** [Mid-NIGHTSHARK/BReC-DM6L](https://github.com/Mid-NIGHTSHARK/BReC-DM6L)
- **Interactive Demo Space:** [Open in Google Colab](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb)
- **Instruct Checkpoint:** [Midnightshark/BReC-DM6L-50M-Instruct](https://huggingface.co/Midnightshark/BReC-DM6L-50M-Instruct)

## Architecture (`DM6L` + `CharHead-16k`)
- **Layer 0 (`local_0`):** `Canon-k4` causal depthwise conv + `SWA-128` RoPE sliding-window attention + `ReLU²` FFN (`V0` residual source).
- **Fast Associative Prelude (`FG2-GDN+`):** Decoupled 8-head Gated DeltaNet (`fg2_d_head=32`).
- **Layer 1 (`local_1`):** `SWA-128` RoPE with `V0` residual mixing.
- **Layers 2–3 (`global_0`, `global_1`):** Shared-KV `Global-NoPE` attention with learnable attention sinks and logarithmic `SSMax` scaling (`alpha * log(n)`), maintaining only **one shared global KV pair** across all 6 layers.
- **Layers 4–5 (`local_2`, `local_3`):** `SWA-128` RoPE refinement with `V0` residual mixing.
- **Compositional `CharHead-16k`:** Digit-atomic `MorphChar-16384` vocabulary + byte-level residual gated by bounded `char_alpha = 2 * sigmoid(char_alpha_logit)` in `(0, 2.0)`.

## Verified Benchmark Summary (`eval_v2` & Zero-Shot Public Suites)
- **Long-Context Extrapolation (trained strictly `<= 2 KB`):** `Code 2K Full = 0.6147`, `Code 4K = 0.5187`, `Code 8K = 0.4825`, **`Code 16K (8×) = 0.4597`**, `Edu 2K Full = 1.1801`.
- **Zero-Leak Algorithmic Reasoning (`0/200` train hash overlap):** **`99.0%` (`198/200`)** (`multi_digit_add = 100.0%`, `var_trace = 100.0%`, `mod_chain = 97.0%`).
- **Systems Efficiency:** **`2,233 KB` FP16 KV cache at 8 KB** (`6.47×` smaller than a 1:1 `18M` dense Transformer control), `833 tok/s` compiled BF16 8K decode on M4 Max.
- **Public Zero-Shot Suites (`~0.51B` tokens seen):** `WikiText-103 BPB = 1.4668` (full test), `SciQ = 71.1%` (full 1k), `ARC-Easy = 38.4%` (full 2,376), `WinoGrande = 49.5%` (full 1,267), `HellaSwag-1k = 31.2%` (`34.3%` byte-norm), `LAMBADA-1k = 12.2%`, `PIQA-1k = 56.5%`.

## Standalone PyTorch Usage
`brec_dm6l_torch.py` is bundled directly in this repository (zero MLX dependency required):
```python
from pathlib import Path
from huggingface_hub import snapshot_download
import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
import sys

repo_dir = Path(snapshot_download("Midnightshark/BReC-DM6L-50M"))
sys.path.insert(0, str(repo_dir))
from brec_dm6l_torch import BReCDM6L50MTorch, BReCDM6LTorchConfig, StaticBReCDM6LTorchEngine
cfg = BReCDM6LTorchConfig.from_json(repo_dir / "config.json")
tok = Tokenizer.from_file(str(repo_dir / "tokenizer.json"))
vb = np.full((tok.get_vocab_size(), cfg.max_token_bytes), 256, dtype=np.int32)
for tid in range(tok.get_vocab_size()):
    raw = tok.decode([tid]).encode("utf-8")[: cfg.max_token_bytes]
    vb[tid, : len(raw)] = list(raw) if raw else [0]

model = BReCDM6L50MTorch(cfg, vocab_bytes_np=vb)
model.load_state_dict(load_file(str(repo_dir / "model.safetensors")), strict=True)
model.eval()
```
"""

INSTRUCT_CARD = """---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-generation
base_model: Midnightshark/BReC-DM6L-50M
tags:
  - dual-memory
  - gated-deltanet
  - nope
  - long-context
  - instruct
  - brec
---

# BReC-DM6L-50M-Instruct (`SFT v4`)

Instruction-tuned checkpoint of [Midnightshark/BReC-DM6L-50M](https://huggingface.co/Midnightshark/BReC-DM6L-50M) (`50.61M` total / `50.02M` inference parameters) fine-tuned for `1,500` steps (`40%` pretraining replay + `<= 1.65 KB` disjoint Document Q&A, KV retrieval, and Python/general Q&A).

- **Try Live in Browser:** [Open in Google Colab](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb)
- **GitHub Repository:** [Mid-NIGHTSHARK/BReC-DM6L](https://github.com/Mid-NIGHTSHARK/BReC-DM6L)

## Prompt Format
```text
### User
<your prompt or document + question>

### Assistant
```
Generation stops cleanly at `### End`.

## Verified `1 KB -> 32 KB` Extrapolation & Retention
- **Passkey48 (`48` trials):** `100.0%` at `1K`, `100.0%` at `4K`, `100.0%` at `8K`.
- **Hard Mid-Doc Distractor Needle:** `87.5%` (`1K`), `100.0%` (`4K`), `100.0%` (`8K`), `75.0%` (`16K`, `8×` train length), `6.2%` (`32K`).
- **Unseen Natural-Language Document Q&A:** `100.0%` (`1K`), `100.0%` (`4K`), `50.0%` (`8K`), `75.0%` (`16K`), `25.0%` (`32K`).
- **Retained Zero-Leak Algorithmic ID:** `99.0%` (`198/200`) | **Public Suites:** `ARC-Easy = 38.7%`, `SciQ = 70.3%`, `WinoGrande = 51.1%`, `HellaSwag-1k = 31.5%` (`33.7%` norm), `PIQA-1k = 56.7%`.
"""

SPACE_README = """---
title: BReC-DM6L-50M-Instruct Demo
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
license: apache-2.0
models:
  - Midnightshark/BReC-DM6L-50M-Instruct
---

# BReC-DM6L-50M-Instruct Interactive Demo
Interactive CPU PyTorch demo of `BReC-DM6L-50M-Instruct` (`50.61M` total / `50.02M` inference parameters), showcasing zero-shot `4 KB` and `16 KB` (`8×` training window) hidden-config document Q&A, Python coding snippets, and live FP16 KV-cache savings (`~4×–6.5×` smaller than dense Transformers).
"""


def main():
    assert (BASE_DIR / "model.safetensors").exists(), f"Missing {BASE_DIR / 'model.safetensors'}"
    assert (INST_DIR / "model.safetensors").exists(), f"Missing {INST_DIR / 'model.safetensors'}"

    api = HfApi()
    who = api.whoami()
    user = who["name"]
    print(f"Authenticated on Hugging Face as: {user}")

    base_repo = f"{user}/BReC-DM6L-50M"
    inst_repo = f"{user}/BReC-DM6L-50M-Instruct"
    space_repo = f"{user}/BReC-DM6L-50M-Demo"

    # 1. Base model repo
    api.create_repo(repo_id=base_repo, repo_type="model", exist_ok=True)
    (BASE_DIR / "README.md").write_text(BASE_CARD)
    shutil.copy2(TORCH_MODEL_FILE, BASE_DIR / "brec_dm6l_torch.py")
    api.upload_folder(
        folder_path=str(BASE_DIR),
        repo_id=base_repo,
        repo_type="model",
        commit_message="Upload BReC-DM6L-50M (v0.16.0-50m-flagship) Apache-2.0",
    )
    print(f"Published Base Model -> https://huggingface.co/{base_repo}")

    # 2. Instruct model repo
    api.create_repo(repo_id=inst_repo, repo_type="model", exist_ok=True)
    (INST_DIR / "README.md").write_text(INSTRUCT_CARD)
    shutil.copy2(TORCH_MODEL_FILE, INST_DIR / "brec_dm6l_torch.py")
    api.upload_folder(
        folder_path=str(INST_DIR),
        repo_id=inst_repo,
        repo_type="model",
        commit_message="Upload BReC-DM6L-50M-Instruct (SFT v4) Apache-2.0",
    )
    print(f"Published Instruct Model -> https://huggingface.co/{inst_repo}")

    # 3. Live Gradio Space
    api.create_repo(repo_id=space_repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td)
        (sp / "README.md").write_text(SPACE_README)
        shutil.copy2(APP_FILE, sp / "app.py")
        shutil.copy2(TORCH_MODEL_FILE, sp / "brec_dm6l_torch.py")
        shutil.copy2(REQ_FILE, sp / "requirements.txt")
        api.upload_folder(
            folder_path=str(sp),
            repo_id=space_repo,
            repo_type="space",
            commit_message="Deploy BReC-DM6L-50M-Instruct interactive Gradio demo",
        )
    print(f"Published Live Demo Space -> https://huggingface.co/spaces/{space_repo}")


if __name__ == "__main__":
    main()
