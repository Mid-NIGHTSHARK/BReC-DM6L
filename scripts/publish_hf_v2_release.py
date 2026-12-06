"""Publishes BReC-DM6L-v2-50M (Base + SFT v5 32KB Instruct) to Hugging Face (keeps v1 repos untouched)."""
from pathlib import Path
from huggingface_hub import HfApi

NAMESPACE = "Midnightshark"
GITHUB_URL = "https://github.com/Mid-NIGHTSHARK/BReC-DM6L"
COLAB_V2_URL = "https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_v2_50M_Demo.ipynb"
BT = "`" * 3

BASE_CARD = f"""---
license: apache-2.0
language:
- en
library_name: pytorch
tags:
- brec-dm6l
- brec-dm6l-v2
- hybrid-attention
- sliding-window-attention
- nope
- deltanet
- engram
- long-context
- safetensors
---

# BReC-DM6L-v2-50M (`v0.18.0-dm6l-v2-50m`)

**`BReC-DM6L-v2-50M`** is the second-generation **6-layer Byte-Recurrent Dual-Memory Hybrid** flagship (`61.02M` total / `51.59M` active training params; `60.43M` total / `51.00M` active inference params), upgrading [`{NAMESPACE}/BReC-DM6L-50M` (`v1`)](https://huggingface.co/{NAMESPACE}/BReC-DM6L-50M) with:
- **`FG2-GDN2-Neg` (`8x32`):** Decoupled channel-wise erase $b_t \\in (0, 2)$ (enabling negative eigenvalues for state flips/swaps) + write $w_t \\in (0, 1)$, scalar decay, and exact $C=32$ block-doubling WY inversion.
- **Dual-Depth `VectorizedEngram` (`after_global2` + `after_global4`, `24+24`):** Single-table $O(1)$ hashed 2/3-gram conditional memory with decoupled `w_k`/`w_v` and unbiased context gating (`+9.4M` sparse lookup params, `+9 KB` fixed state, zero per-token KV growth).

Pretrained single-pass on **`1,500 MB`** (`~0.51B` tokens, strictly **`<= 2 KB` context**) on a single Apple Mac Studio M4 Max (`4.24 GB` peak RAM, `9.88 hrs`).

- **GitHub:** {GITHUB_URL}
- **v2 Instruct (100% 32 KB Needle):** https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-50M-Instruct
- **1-Click Interactive 32 KB Colab Demo:** [Open in Google Colab]({COLAB_V2_URL})
- **Previous Generation (`v1`):** https://huggingface.co/{NAMESPACE}/BReC-DM6L-50M

## `v1` vs `v2` Flagship Results (`1,500 MB`, Identical `eval_v2`)

| Metric | `BReC-DM6L-50M` (`v1`) | **`BReC-DM6L-v2-50M`** | Delta |
| :--- | :---: | :---: | :---: |
| Code 2K Full BPB | `0.6147` | **`0.6081`** | **`-1.07%`** |
| Code 8K (`512 KB` Matched) | `0.4825` | **`0.4763`** | **`-1.28%`** |
| Code 16K (`8x` Train Context) | `0.4597` | **`0.4522`** | **`-1.63%`** |
| Edu 2K Full BPB | `1.1801` | **`1.1732`** | **`-0.58%`** |
| Zero-Leak 1500M Algo ID | `99.0%` | **`99.5%`** (`199/200`) | **`+0.5%`** |
| Base Passkey48 Digit BPB (`1K / 8K`) | `1.99 / 2.02` | **`1.46 / 1.80`** | **`-26.8% / -11.0%`** |
| WikiText-103 BPB (External) | `1.4668` | **`1.4397`** | **`-0.0271`** |
| ARC-Easy ByteNorm / PIQA-1k / HellaSwag-1k Norm | `35.7% / 56.5% / 34.3%` | **`37.0% / 58.1% / 34.7%`** | **`+1.3% / +1.6% / +0.4%`** |
| 8 KB KV Cache | `2,233 KB` | **`2,242 KB`** (`6.45x` < 18M dense) | `+9 KB` fixed |
| Cold BF16 8K Decode (M4 Max) | `848 tok/s` | **`824 tok/s`** (`24.3 ms` prefill) | `-2.8%` |

*Honest note:* Zero-shot OOD `var_trace` reached `100%` at `18M-v2` (`mc8k_v3`), whereas at `50M` (`mc16k_v1`, 3-4 hop training data) both `v1` (`16.0%`) and `v2` (`13.5%`) exhibit capacity-driven attention shortcutting on unseen 7-9 hop chains despite `99.5%` ID accuracy.

## Standalone PyTorch Usage (Verified `max_abs_diff = 5.34e-5` vs MLX)

{BT}python
from pathlib import Path
import sys
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

repo_dir = Path(snapshot_download("{NAMESPACE}/BReC-DM6L-v2-50M"))
sys.path.insert(0, str(repo_dir))
from brec_dm6l_v2_torch import BReCDM6LV250MTorch, BReCDM6LV2TorchConfig, StaticBReCDM6LV2TorchEngine

tok = Tokenizer.from_file(str(repo_dir / "tokenizer.json"))
cfg = BReCDM6LV2TorchConfig.from_json(repo_dir / "config.json")
model = BReCDM6LV250MTorch(cfg)
model.load_state_dict(load_file(str(repo_dir / "model.safetensors")), strict=True)
model.eval()

eng = StaticBReCDM6LV2TorchEngine(model, global_cap=4096)
ids = tok.encode("def binary_search(arr, target):\\n").ids
logits, state = eng.prefill(torch.tensor([ids], dtype=torch.long))
nxt = int(torch.argmax(logits[0, -1]).item())
out = [nxt]
for _ in range(48):
    nxt = int(torch.argmax(eng.decode_one(nxt, state)).item())
    out.append(nxt)
print(tok.decode(out))
{BT}
"""

INSTRUCT_CARD = f"""---
license: apache-2.0
language:
- en
library_name: pytorch
tags:
- brec-dm6l
- brec-dm6l-v2
- long-context
- document-qa
- needle-in-a-haystack
- safetensors
---

# BReC-DM6L-v2-50M-Instruct (`SFT v5` — `100%` `32 KB` Zero-Shot Retrieval)

**`BReC-DM6L-v2-50M-Instruct`** is the `SFT v5` post-trained checkpoint of [`{NAMESPACE}/BReC-DM6L-v2-50M`](https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-50M) (`60.43M` inference / `51.00M` active params, `bfloat16` safetensors).

Trained strictly on **`<= 1.65 KB`** document Q&A and key-value retrieval windows (`1,200` steps, `50%` pretraining replay, zero overlap with evaluation keys or filler), it extrapolates zero-shot up to **`32 KB` (`16x` training length)** with **`~2.24 MB` KV at 8 KB**.

- **1-Click Interactive 32 KB Colab Demo:** [Open in Google Colab]({COLAB_V2_URL})
- **Base Checkpoint (`v2`):** https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-50M
- **GitHub:** {GITHUB_URL}
- **Previous Generation (`v1` Instruct):** https://huggingface.co/{NAMESPACE}/BReC-DM6L-50M-Instruct

## Zero-Shot `1 KB -> 32 KB` (`16x` Context) Retrieval (`SFT v5` vs `v1 SFT v4`)

| Context Length | Multiple of `2 KB` Train | Passkey48 EM | Hard Mid-Doc Distractor Needle (`v2` vs `v1`) | Natural-Language Doc Q&A (`v2` vs `v1`) |
| :--- | :---: | :---: | :---: | :---: |
| **1K** | `0.5x` | **`100.0%`** | **`100.0%`** (`v1`: `87.5%`) | **`100.0%`** (`v1`: `100.0%`) |
| **4K** | `2x` | **`100.0%`** | **`100.0%`** (`v1`: `100.0%`) | **`100.0%`** (`v1`: `100.0%`) |
| **8K** | `4x` | **`100.0%`** | **`100.0%`** (`v1`: `100.0%`) | **`100.0%`** (`v1`: `50.0%`) |
| **16K** | `8x` | — | **`100.0%`** (`v1`: `75.0%`) | **`93.8%`** (`v1`: `75.0%`) |
| **32K** | `16x` | — | **`100.0%`** (`v1`: `6.2%`) | **`81.2%`** (`v1`: `25.0%`) |

- **External Benchmarks Post-SFT (`M62`):** WikiText-103 **`1.4674`** (`-0.0708` vs `v1` Instruct), ARC-Easy ByteNorm **`37.4%`**, HellaSwag-1k **`32.0%`** raw, PIQA-1k **`59.0%`**, Zero-Leak 1500M Algo ID **`99.0%`**.
- **Scope:** Designed as a compact `1K-32K` grounded document-retrieval and architecture demonstration model (`~0.51B` pretraining tokens), not a general-purpose open-ended chat assistant.

## Prompt Format & Standalone PyTorch Usage

{BT}python
from pathlib import Path
import sys
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

repo_dir = Path(snapshot_download("{NAMESPACE}/BReC-DM6L-v2-50M-Instruct"))
sys.path.insert(0, str(repo_dir))
from brec_dm6l_v2_torch import BReCDM6LV250MTorch, BReCDM6LV2TorchConfig, StaticBReCDM6LV2TorchEngine

tok = Tokenizer.from_file(str(repo_dir / "tokenizer.json"))
cfg = BReCDM6LV2TorchConfig.from_json(repo_dir / "config.json")
model = BReCDM6LV250MTorch(cfg)
model.load_state_dict(load_file(str(repo_dir / "model.safetensors")), strict=True)
model.eval()

eng = StaticBReCDM6LV2TorchEngine(model, global_cap=13312)
prompt = "### User\\nDocument:\\n[RECORD] orbital_relay_code = 1184\\n\\nQuestion: What is the numeric value of orbital_relay_code?\\n\\n### Assistant\\n"
ids = tok.encode(prompt).ids
logits, state = eng.prefill(torch.tensor([ids], dtype=torch.long))
nxt = int(torch.argmax(logits[0, -1]).item())
out = [nxt]
for _ in range(48):
    if "### End" in tok.decode(out):
        break
    nxt = int(torch.argmax(eng.decode_one(nxt, state)).item())
    out.append(nxt)
print(tok.decode(out).split("### End")[0].strip())
{BT}
"""


def main():
    api = HfApi()
    me = api.whoami()["name"]
    print(f"Authenticated on Hugging Face as: {me}")

    base_dir = Path("export/hf_brec_dm6l_v2_50m_base")
    inst_dir = Path("export/hf_brec_dm6l_v2_50m_instruct")
    (base_dir / "README.md").write_text(BASE_CARD)
    (inst_dir / "README.md").write_text(INSTRUCT_CARD)

    for repo_id, folder, msg in [
        (f"{NAMESPACE}/BReC-DM6L-v2-50M", base_dir, "Upload BReC-DM6L-v2-50M (bf16 PyTorch safetensors, 5.34e-5 MLX parity)"),
        (f"{NAMESPACE}/BReC-DM6L-v2-50M-Instruct", inst_dir, "Upload BReC-DM6L-v2-50M-Instruct SFT v5 (100% 32KB Distractor Needle)"),
    ]:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model", commit_message=msg)
        print(f"LIVE -> https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
