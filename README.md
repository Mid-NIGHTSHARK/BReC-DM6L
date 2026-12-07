# BReC-DM6L — Byte-Recurrent Dual-Memory Hybrid Language Models

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![HF v2-91M Base](https://img.shields.io/badge/HF%20v2--91M%20Base-BReC--DM6L--v2--91M-brightgreen)](https://huggingface.co/Midnightshark/BReC-DM6L-v2-91M)
[![HF v2-91M Instruct](https://img.shields.io/badge/HF%20v2--91M%20Instruct-100%25%20n%3D64%2032KB-orange)](https://huggingface.co/Midnightshark/BReC-DM6L-v2-91M-Instruct)
[![Colab 91M Demo](https://img.shields.io/badge/Colab%20Demo-91M%2032KB%20UI-blue)](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_v2_91M_Demo.ipynb)
[![HF v2 Base](https://img.shields.io/badge/HF%20v2%20Base-BReC--DM6L--v2--50M-brightgreen)](https://huggingface.co/Midnightshark/BReC-DM6L-v2-50M)
[![HF v2 Instruct](https://img.shields.io/badge/HF%20v2%20Instruct-100%25%2032KB%20Needle-orange)](https://huggingface.co/Midnightshark/BReC-DM6L-v2-50M-Instruct)
[![Colab v2 Demo](https://img.shields.io/badge/Colab%20Demo-v2%2032KB%20UI-blue)](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_v2_50M_Demo.ipynb)
[![HF v1 Base](https://img.shields.io/badge/HF%20v1%20Base-BReC--DM6L--50M-yellow)](https://huggingface.co/Midnightshark/BReC-DM6L-50M)

**`BReC-DM6L`** is a 6-layer **Byte-Recurrent Dual-Memory Hybrid** architecture designed for extreme KV-cache efficiency and zero-shot long-context extrapolation without rotary positional collapse.

Pretrained single-pass on **`1,500 MB`** (`~0.51B` tokens, strictly **`<= 2 KB` context window**) on a single Apple Mac Studio M4 Max (`4.24 GB` peak RAM), our latest flagship **`BReC-DM6L-v2-50M` (`v0.18.0-dm6l-v2-50m`)** adds **`FG2-GDN2-Neg`** (decoupled erase/write with negative eigenvalues) and **Dual-Depth `VectorizedEngram`** (`after_global2` + `after_global4`, sparse $O(1)$ 2/3-gram tables) over `v1` (`v0.16.0-50m-flagship`) to achieve:
- **`6.45x` smaller 8 KB KV cache** (`2,242 KB` vs `14,456 KB` for a 1:1 `18M` dense Transformer control) with **one shared global KV pair** across all 6 layers.
- **All-time compression & length extrapolation records (`8x` training length):** `Code 2K = 0.6081 -> Code 8K = 0.4763 -> Code 16K = 0.4522` BPB, `Edu 2K = 1.1732`, `WikiText-103 = 1.4397` (`-0.0271` over `v1`).
- **`99.5%` (`199/200`) zero-leak algorithmic exact match** and **`824 tok/s`** cold BF16 8K decode (`24.3 ms` prefill).
- **`100.0%` zero-shot `32 KB` (`16x` training length) Distractor Needle** and **`81.2%` `32 KB` Natural-Language Document Q&A** after lightweight `SFT v5` (trained strictly `<= 1.65 KB`).
- **Standalone PyTorch port (`export/brec_dm6l_v2_torch.py`):** Verified against MLX (`max_abs_diff = 5.34e-5` FP32 forward, `4.77e-5` static KV engine, exact `16/16` greedy token parity on BF16 export).

---

## 1. Full `v1 -> v2` Scaling Curve (`9M -> 18M -> 50M`, Calibrated `eval_v2`)

| Model | Data | Params (Active) | Peak RAM | 8 KB KV | Code 2K | Code 8K (`512KB`) | Code 16K (`8x`) | Edu 2K | Algo ID (`0`-Leak) | Algo OOD (`vt`) | 8K Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-9M` (`v1`) | `252 MB` | `9.17M` (`9.17M`) | `1.59 GB` | `1,203 KB` | `0.8353` | `0.7053` | — | `1.4233` | `80.0%` | `22.5%` (`34%`) | `1,062 tok/s` |
| `BReC-DM6L-v2-9M` (`M60-B`) | `252 MB` | `14.13M` (`9.42M`) | `2.03 GB` | `1,208 KB` | `0.8194` | `0.6890` | — | `1.4141` | `83.0%` | `38.5%` (`89%`) | `904 tok/s` |
| `B0-Standard-18M` (Dense Control) | `503 MB` | `18.62M` (`18.62M`) | `2.69 GB` | `14,456 KB` | `0.7557` | `1.4607` *(collapse)* | — | `1.3360` | `75.5%` | `18.5%` (`30%`) | `686 tok/s` |
| `BReC-DM6L-18M` (`v1`) | `503 MB` | `18.65M` (`18.65M`) | `2.12 GB` | `2,380 KB` | `0.7305` | `0.6172` | `0.6007`* | `1.3220` | `83.5%` | `20.0%` (`35%`) | `1,051 tok/s` |
| `BReC-DM6L-v2-18M` (`M59`) | `503 MB` | `25.39M` (`19.09M`) | `2.58 GB` | `2,383 KB` | `0.7241` | `0.6138` | — | `1.3120` | `84.5%` | **`43.0%` (`100%`)** | `858 tok/s` |
| `BReC-DM6L-50M` (`v1`, `v0.16.0`) | `1,500 MB` | `50.61M` (`50.61M`) | `3.92 GB` | `2,233 KB` | `0.6147` | `0.4825` | `0.4597` | `1.1801` | `99.0%` | `16.0%` (`24%`) | `848 tok/s` |
| **`BReC-DM6L-v2-50M` (`v0.18.0`)** | **`1,500 MB`** | **`61.02M` (`51.59M`)** | **`4.24 GB`** | **`2,242 KB`** | **`0.6081`** | **`0.4763`** | **`0.4522`** | **`1.1732`** | **`99.5%`** | `13.5%` (`20%`) | **`824 tok/s`** |

---

## 2. External Zero-Shot Public Benchmarks (`v1` vs `v2`, `~0.51B` Tokens)

Evaluated via `brec/public_eval.py` (full test/val splits for `WikiText-103`, `ARC-Easy`, `SciQ`, `WinoGrande-XL`; first `1,000` items for `LAMBADA-OpenAI`, `HellaSwag`, `PIQA`):

| Model | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-50M` Base (`v1`) | `1.4668` | **`12.2%`** | `38.4%` / `35.7%` | **`71.1%`** | `49.5%` | `31.2%` / `34.3%` | `56.5%` |
| **`BReC-DM6L-v2-50M` Base (`v2`)** | **`1.4397`** | `11.7%` | `37.8%` / **`37.0%`** | `68.3%` | **`49.8%`** | **`31.6%` / `34.7%`** | **`58.1%`** |
| `BReC-DM6L-50M-Instruct` (`v1` SFT v4) | `1.5382` | `10.4%` | `38.7%` / `35.8%` | `70.3%` | `51.1%` | `31.5%` / `33.7%` | `56.7%` |
| **`BReC-DM6L-v2-50M-Instruct` (`v2` SFT v5)** | **`1.4674`** | **`11.5%`** | `37.4%` / **`37.4%`** | `68.7%` | `48.8%` | **`32.0%`** / `33.6%` | **`59.0%`** |

## 3. Zero-Shot `1 KB -> 32 KB` (`16x` Context) Retrieval (`v2 SFT v5` vs `v1 SFT v4`)

| Context Length | Passkey48 EM | Hard Mid-Doc Distractor Needle (`v2` vs `v1`) | Natural-Language Doc Q&A (`v2` vs `v1`) |
| :--- | :---: | :---: | :---: |
| **1K / 4K / 8K** | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** (`v1`: `87.5% / 100% / 100%`) | **`100% / 100% / 100%`** (`v1`: `100% / 100% / 50%`) |
| **16K (`8x`)** | — | **`100.0%`** (`v1`: `75.0%`) | **`93.8%`** (`v1`: `75.0%`) |
| **32K (`16x`)** | — | **`100.0%`** (`v1`: `6.2%`) | **`81.2%`** (`v1`: `25.0%`) |

---

## 4. Checkpoints & Standalone PyTorch Quickstart

- **v2 Checkpoints:** [`Midnightshark/BReC-DM6L-v2-50M`](https://huggingface.co/Midnightshark/BReC-DM6L-v2-50M) · [`Midnightshark/BReC-DM6L-v2-50M-Instruct`](https://huggingface.co/Midnightshark/BReC-DM6L-v2-50M-Instruct) · [1-Click Colab v2 Demo](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_v2_50M_Demo.ipynb)
- **v1 Checkpoints (Preserved):** [`Midnightshark/BReC-DM6L-50M`](https://huggingface.co/Midnightshark/BReC-DM6L-50M) · [`Midnightshark/BReC-DM6L-50M-Instruct`](https://huggingface.co/Midnightshark/BReC-DM6L-50M-Instruct) · [Colab v1 Demo](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb)
- **Standalone PyTorch Files:** `export/brec_dm6l_v2_torch.py`, `export/convert_mlx_v2_to_torch.py`, `export/app_v2.py`, `tests/test_m63_v2_torch_parity.py`

```bash
pip install -r export/requirements.txt
python export/app_v2.py
```
