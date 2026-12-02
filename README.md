# BReC-DM6L — Byte-Recurrent Dual-Memory Hybrid Language Models

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Hugging Face Base](https://img.shields.io/badge/HF%20Base-Midnightshark%2FBReC--DM6L--50M-yellow)](https://huggingface.co/Midnightshark/BReC-DM6L-50M)
[![Hugging Face Instruct](https://img.shields.io/badge/HF%20Instruct-Midnightshark%2FBReC--DM6L--50M--Instruct-orange)](https://huggingface.co/Midnightshark/BReC-DM6L-50M-Instruct)
[![Live Demo](https://img.shields.io/badge/Open%20in%20Colab-Interactive%20Demo-blue)](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb)

**`BReC-DM6L`** is a 6-layer **Byte-Recurrent Dual-Memory Hybrid** architecture designed for extreme KV-cache efficiency and zero-shot long-context extrapolation without rotary positional collapse. Pretrained single-pass on **`1,500 MB`** (`~0.51B` tokens, strictly **`<= 2 KB` context window**) on a single Apple Mac Studio M4 Max (`3.92 GB` peak RAM), **`BReC-DM6L-50M` (`v0.16.0-50m-flagship`)** achieves:

- **`6.47×` smaller 8 KB KV cache** (`2,233 KB` vs `14,456 KB` for a 1:1 `18M` dense Transformer control) with only **one shared global KV pair** across all 6 layers.
- **Monotonic zero-shot length extrapolation out to `16 KB` (`8×` training length):** `Code 2K = 0.6147 -> Code 8K = 0.4825 -> Code 16K = 0.4597` BPB.
- **`99.0%` (`198/200`) zero-leak algorithmic exact match** (`0/200` train hash overlap) and **`833 tok/s`** compiled BF16 8K decode (`4,787 B/s`).
- **Standalone PyTorch port (`export/brec_dm6l_torch.py`):** Verified against MLX (`max_abs_diff = 6.29e-5` FP32 forward, `3.62e-5` static KV engine, exact `16/16` greedy token parity), ready for Linux GPUs and Google Cloud TPUs (TorchTPU).

---

## 1. Flagship Scaling Curve (`9M -> 18M -> 50M`, Calibrated `eval_v2`)

| Model | Single-Pass Data | Params | Peak RAM | 8 KB KV | Code 2K Full | Code 8K (`512KB`) | Code 16K (`8×`) | Edu 2K Full | Algo ID (`0`-Leak) | Algo OOD | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-9M` (`v0.15.0`) | `252 MB` | `9.17M` | `1.59 GB` | `1,203 KB` | `0.8353` | `0.7053` | — | `1.4233` | `80.0%` | `22.5%` | `1,062 tok/s` (`9.8ms`) |
| `B0-Standard-18M` (1:1 Dense Control) | `503 MB` | `18.62M` | `2.69 GB` | `14,456 KB` | `0.7557` | `1.4607` *(collapse)* | — | `1.3360` | `75.5%` | `18.5%` | `686 tok/s` (`9.3ms`) |
| `BReC-DM6L-18M` (`v0.15.0-18m`) | `503 MB` | `18.65M` | `2.12 GB` | `2,380 KB` | `0.7305` | `0.6172` | `0.6007`* | `1.3220` | `83.5%` | `20.0%` | `1,051 tok/s` (`14.1ms`) |
| **`BReC-DM6L-50M` (`v0.16.0`)** | **`1,500 MB`** (`~0.51B` tok) | **`50.61M`** | **`3.92 GB`** | **`2,233 KB`** | **`0.6147`** | **`0.4825`** | **`0.4597`** | **`1.1801`** | **`99.0%`** | **`16.0%`** | **`833 tok/s`** (`23.2ms`) |

*\*`18M` 16K Code BPB measured on `18M + SFT v3` (M49); `50M` 16K Code BPB (`0.4597`) is base pretraining. `50M` has `50,610,529` total training parameters and `50,019,169` inference parameters (excluding the training-only auxiliary MTP head).*

---

## 2. External Zero-Shot Public Benchmarks (`Milestone 51`)

Evaluated via `brec/public_eval.py` (exact split sizes: `WikiText-103` full test, `ARC-Easy` full `2,376` test, `SciQ` full `1,000` test, `WinoGrande-XL` full `1,267` val, and first `1,000`-item subsets for `LAMBADA-OpenAI`, `HellaSwag`, and `PIQA`):

| Model | Tokens Seen | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-18M` Base | `~0.18B` (`503 MB`) | `1.5940` | `10.5%` | `31.9%` / `31.9%` | `67.9%` | `51.1%` | `31.3%` / `33.6%` | `55.5%` |
| **`BReC-DM6L-50M` Base** | **`~0.51B`** (`1.5 GB`) | **`1.4668`** | **`12.2%`** | **`38.4%` / `35.7%`** | **`71.1%`** | `49.5%` | `31.2%` / **`34.3%`** | `56.5%` |
| **`BReC-DM6L-50M-Instruct` (`SFT v4`)** | `+49 MB` SFT | `1.5382` | `10.4%` | **`38.7%` / `35.8%`** | `70.3%` | **`51.1%`** | **`31.5%` / `33.7%`** | **`56.7%`** |

---

## 3. Repository Map & Documentation
- **[docs/TECHNICAL_REPORT_50M.md](docs/TECHNICAL_REPORT_50M.md)** — Full architectural breakdown, `50M` stabilization ablation (`char_alpha` bounding + `1e-4` Z-loss), scaling tables, and honest caveats.
- **[docs/TRC_PROPOSAL_DRAFT.md](docs/TRC_PROPOSAL_DRAFT.md)** — Google TPU Research Cloud (TRC) scaling proposal (`50M -> 150M` at `20B` tokens).
- **[export/brec_dm6l_torch.py](export/brec_dm6l_torch.py)** — Standalone PyTorch model & static KV/FG2 decode engine (zero MLX dependency).
- **[export/convert_mlx_to_torch.py](export/convert_mlx_to_torch.py)** — MLX-to-PyTorch `safetensors` converter.
- **[export/app.py](export/app.py)** — Gradio interactive Q&A demo (`4 KB` / `16 KB` document Q&A + live KV-cache telemetry).
- **[tests/test_m52_torch_parity.py](tests/test_m52_torch_parity.py)** — 5-test numerical parity suite (`max_abs_diff = 6.29e-5`).

## 4. Quickstart (Standalone PyTorch)
```bash
pip install -r export/requirements.txt
python export/app.py
```

## License & Citation
Released under the [Apache License 2.0](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX/citation metadata.
