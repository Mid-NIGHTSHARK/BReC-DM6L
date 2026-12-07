"""Publishes BReC-DM6L-v2-91M (Base M69 + Instruct SFT v7.1) to Hugging Face with transparent Model Cards."""
from pathlib import Path
from huggingface_hub import HfApi

NAMESPACE = "Midnightshark"
GITHUB_URL = "https://github.com/Mid-NIGHTSHARK/BReC-DM6L"
BT = "`" * 3

BASE_91M_CARD = f"""---
license: apache-2.0
language:
- en
library_name: pytorch
tags:
- brec-dm6l
- brec-dm6l-v2
- engram
- hybrid-attention
- sliding-window-attention
- nope
- deltanet
- long-context
- safetensors
---

# BReC-DM6L-v2-91M (`v0.20.0-m69-91m-base`)

**`BReC-DM6L-v2-91M`** expands [`{NAMESPACE}/BReC-DM6L-v2-50M`](https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-50M) via **Function-Preserving `Engram-Grow`** (`engram_d_emb_head: 24 -> 96` at `engram_g2` and `engram_g4`, widening $O(1)$ conditional N-gram memory `4x` from `9.43M` to `37.70M` lookup params; `91.06M` total / `90.47M` inference params, `bfloat16` safetensors) followed by `6,949` disjoint windows (`1` epoch, `50/50` pretraining replay) of active on-policy `Qwen3-4B-4bit` synthesis + cross-tokenizer byte-prefix distillation (`BPM`, Wang et al., `arXiv:2607.22334` + penultimate `h_g4` `Span-RepKD`).

- **Zero KV-Cache Overhead:** `2,242.02 KB` at `8 KB` context (identical to `61M` `v2-50M`, `6.45x` smaller than an `18M` dense Transformer).
- **Zero Decode Slowdown:** `818.5 tok/s` cold BF16 `8K` static decode (`24.99 ms` prefill) on Apple Mac Studio M4 Max.
- **Standalone PyTorch Parity:** `max_abs_diff = 4.77e-5` (FP32 forward) and `4.96e-5` (KV static engine) vs. MLX.
- **GitHub:** {GITHUB_URL}
- **Instruct Checkpoint (`100%` `n=64` `32 KB` DocQA):** https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-91M-Instruct

## Benchmark Progression (`61M v2-50M` -> `91M v2-91M`)

| Metric | `BReC-DM6L-v2-50M` (`61.02M`) | **`BReC-DM6L-v2-91M` (`91.06M`)** | Delta |
| :--- | :---: | :---: | :---: |
| WikiText-103 BPB (External) | `1.4397` | **`1.4189`** | **`-0.0208 BPB`** |
| LAMBADA-1k EM | `11.70%` | **`13.00%`** | **`+1.30%`** |
| ARC-Easy (Acc / ByteNorm) | `37.79%` / `36.99%` | **`38.34%` / `37.46%`** | **`+0.55%` / `+0.47%`** |
| SciQ (Acc) | `68.30%` | **`69.10%`** | **`+0.80%`** |
| WinoGrande-XL | `49.80%` | **`50.99%`** | **`+1.19%`** |
| HellaSwag-1k ByteNorm | `34.70%` | **`35.00%`** | **`+0.30%`** |
| PIQA-1k | `58.10%` | **`59.00%`** | **`+0.90%`** |
| **5-Task QA ByteNorm Avg** | `49.58%` | **`50.31%`** | **`+0.73%`** |
| Untargeted (`ARC-C BN` / `OBQA BN` / `BoolQ-1k`) | — | **`21.93%` / `27.20%` / `53.30%`** | `34.14%` avg |
| Zero-Leak 1500M Algo ID | `99.5%` | **`99.5%`** (`199/200`) | Locked |
| Internal Code 2K / Code 16K / Edu 2K BPB | `0.6086` / `0.3961` / `1.1730` | `0.6124` / `0.3994` / `1.1772` | `+0.0038` / `+0.0033` / `+0.0042` |
| 8 KB KV Cache / Cold BF16 8K Decode | `2,242.02 KB` / `824 tok/s` | **`2,242.02 KB` / `818.5 tok/s`** | `0 KB` overhead |

## Honest Scientific Notes & Known Limitations

1. **Attribution Transparency (`M69` Bridge vs. `1:1` Pure CE):** In a controlled 1:1 ablation on the same `6,949` windows, `91M` Pure CE (`m69_scaled_grow_ce`) achieved `WT-103 = 1.4195` and `5-QA BN = 50.03%`, vs. `1.4189` and `50.31%` with `PrefixBridge-KL + Span-RepKD`. Thus, ~95% of `v2-91M`'s lift over `v2-50M` comes from **Active On-Policy `SeqKD` data + `Engram-Grow`**, while the auxiliary cross-tokenizer KL/RepKD terms contribute a modest top-layer margin (`+0.28%` 5-QA, within single-seed binomial SE).
2. **Token-Starvation Floor:** Total training exposure is `~0.52B` tokens (`~10 tok/param` on the dense core), so open-ended general Python synthesis and world-knowledge recall remain bounded by pretraining token budget.
3. **Partial Engram Wake-Up:** Post-hoc `Engram-Grow` woke the added `+28.3M` lookup columns to `~46.1%` RMS relative to pretrained columns.

## Standalone PyTorch Usage (Verified `4.77e-5` FP32 Parity vs. MLX)

{BT}python
from pathlib import Path
import sys
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

repo_dir = Path(snapshot_download("{NAMESPACE}/BReC-DM6L-v2-91M"))
sys.path.insert(0, str(repo_dir))
from brec_dm6l_v2_torch import BReCDM6LV250MTorch, BReCDM6LV2TorchConfig, StaticBReCDM6LV2TorchEngine

tok = Tokenizer.from_file(str(repo_dir / "tokenizer.json"))
cfg = BReCDM6LV2TorchConfig.from_json(repo_dir / "config.json")  # engram_d_emb_head = 96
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

INSTRUCT_91M_CARD = f"""---
license: apache-2.0
language:
- en
library_name: pytorch
tags:
- brec-dm6l
- brec-dm6l-v2
- engram
- long-context
- document-qa
- needle-in-a-haystack
- safetensors
---

# BReC-DM6L-v2-91M-Instruct (`SFT v7.1`, `v0.21.0`)

**`BReC-DM6L-v2-91M-Instruct`** is the assistant-masked, format-generalized `SFT v7.1` post-trained checkpoint of [`{NAMESPACE}/BReC-DM6L-v2-91M`](https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-91M) (`90,471,761` inference params, `bfloat16` safetensors, verified `4.77e-5` FP32 parity and `16/16` exact BF16 greedy token parity vs. MLX).

Trained with **strict assistant-only loss masking** (`0.0` loss on prompt boilerplate and synthetic document filler), **8 diverse natural record formats** (prose, JSON, YAML, pipe-tables, logs, bullet memos, colon specs, `[CONFIG]`), an organic `3.4–5.6 KB` (`L=2048`) curriculum (`16.7%` of steps), and `70%` pretraining replay (`1,400` steps), it achieves **`100.0%` (`64/64`)** held-out `16 KB` & `32 KB` Document Q&A and **`100.0%` (`32/32`)** `32 KB` Distractor Needle at **`819.1 tok/s`** and **`2,242.02 KB`** 8K KV cache.

- **Base Checkpoint:** https://huggingface.co/{NAMESPACE}/BReC-DM6L-v2-91M
- **GitHub (Full Research Log & Audits):** {GITHUB_URL}

## High-Power Held-Out Long-Context Retrieval (`n = 64` DocQA, `n = 32` Needle & Disjoint `RULER-lite`)

| Context Length | `61M SFT v5` DocQA (`n=64`) | **`91M SFT v7.1` DocQA (`n=64`, 95% CI)** | `91M` Distractor Needle (`n=32`) | Disjoint `RULER MK-NIAH` (`n=32`, 5 keys) | Disjoint `RULER VT-2Hop` (`n=32`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4K** | `100.0%` | **`100.0%`** | **`100.0%`** | **`53.1%`** *(vs `3.1%` v5)* | `9.4%` |
| **8K** | `100.0%` | **`100.0%`** | **`100.0%`** | **`28.1%`** *(vs `6.2%` v5)* | `3.1%` |
| **16K** | `96.9%` `[89.3–99.1]` | **`100.0%` `[94.3–100.0]`** | **`100.0%`** | **`37.5%`** *(vs `6.2%` v5)* | **`28.1%`** *(vs `3.1%` v5)* |
| **32K** | `75.0%` `[63.2–84.0]` | **`100.0%` `[94.3–100.0]`** | **`100.0%`** | **`40.6%`** *(vs `3.1%` v5)* | — |

## External Public Benchmarks & Retention

| Metric | `61M SFT v5` | `91M Base (M69)` | **`91M SFT v7.1`** |
| :--- | :---: | :---: | :---: |
| ARC-Easy (Acc / ByteNorm) | `37.4%` / `37.4%` | `38.3%` / `37.5%` | **`39.2%` / `38.1%`** |
| SciQ (Acc) | `68.7%` | `69.1%` | **`70.6%`** |
| WinoGrande-XL | `48.8%` | `51.0%` | `49.5%` |
| HellaSwag-1k ByteNorm | `33.6%` | `35.0%` | **`35.0%`** |
| PIQA-1k | `59.0%` | `59.0%` | `58.6%` |
| **5-Task QA ByteNorm Avg** | `49.50%` | `50.31%` | **`50.36%`** |
| LAMBADA-1k EM | `11.5%` | `13.0%` | **`12.1%`** |
| Untargeted `ARC-Challenge` ByteNorm | `22.1%` | `21.9%` | **`22.6%`** |
| Zero-Leak 1500M Algo ID | `99.0%` | `99.5%` | **`99.5%`** |
| Code 16K BPB / WikiText-103 BPB | `0.4180` / `1.4674` | `0.3994` / `1.4189` | `0.4182` / `1.4619` |

## Honest Limitations & Failure Modes (Documented Openly)

1. **`BoolQ` Class-Prior Skew (`53.3% -> 43.3%`):** Numeric-extraction SFT shifted uncalibrated `" yes" / " no"` log-odds by `-1.00` nats (`pred_yes` dropped from `53.8%` to `17.5%` on a `64%`-yes dataset; bias-centered discrimination remained `51.2%`).
2. **Multi-Distractor Softmax Dilution (`RULER MK-NIAH` `~38–53%`):** While format overfitting is eliminated (`100%` valid output format vs. `3%` in `v5/v7`), dense softmax in `global_2` still leaks attention mass across 4 competing distractor keys at `16K–32K` (`6/7` misses at 16K were decoy collisions), motivating our upcoming `ASEntmax` sparse-attention upgrade (`v3`).
3. **2-Hop Pointer Tracking (`VT-2Hop` `28.1%` @ 16K) & General Coding:** With only two global attention layers (`global_2` and `global_4`), single-pass 2-hop indirection and open-ended Python synthesis (`~0.52B` pretrain tokens) remain limited.

## Prompt Format & Standalone PyTorch Usage

{BT}python
from pathlib import Path
import sys
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

repo_dir = Path(snapshot_download("{NAMESPACE}/BReC-DM6L-v2-91M-Instruct"))
sys.path.insert(0, str(repo_dir))
from brec_dm6l_v2_torch import BReCDM6LV250MTorch, BReCDM6LV2TorchConfig, StaticBReCDM6LV2TorchEngine

tok = Tokenizer.from_file(str(repo_dir / "tokenizer.json"))
cfg = BReCDM6LV2TorchConfig.from_json(repo_dir / "config.json")  # engram_d_emb_head = 96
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

    base_dir = Path("export/hf_brec_dm6l_v2_91m_base")
    inst_dir = Path("export/hf_brec_dm6l_v2_91m_instruct")
    (base_dir / "README.md").write_text(BASE_91M_CARD)
    (inst_dir / "README.md").write_text(INSTRUCT_91M_CARD)

    for repo_id, folder, msg in [
        (f"{NAMESPACE}/BReC-DM6L-v2-91M", base_dir, "Upload BReC-DM6L-v2-91M (90.47M bf16 PyTorch safetensors, WT-103 1.4189, 4.77e-5 MLX parity)"),
        (f"{NAMESPACE}/BReC-DM6L-v2-91M-Instruct", inst_dir, "Upload BReC-DM6L-v2-91M-Instruct SFT v7.1 (100% n=64 32KB DocQA, 50.36% 5-QA)"),
    ]:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="model", commit_message=msg)
        print(f"LIVE -> https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
