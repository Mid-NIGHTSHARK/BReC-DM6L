# Google TPU Research Cloud (TRC) Research Proposal

## Project Title
**Scaling `BReC-DM6L` — Byte-Recurrent Dual-Memory Hybrid Transformers with 6.5× Smaller KV Cache and Zero-Shot 16× Context Extrapolation**

## Applicant & Open-Science Commitment
- **Affiliation:** Marwadi University (Gujarat, India) — Independent / Academic Open-Science Research
- **License:** **Apache License 2.0** (all training code, PyTorch/TorchTPU model code, evaluation harness, technical reports, and pretrained checkpoints released publicly)
- **GitHub Repository:** [https://github.com/Mid-NIGHTSHARK/BReC-DM6L](https://github.com/Mid-NIGHTSHARK/BReC-DM6L) (`v0.16.0-50m-flagship`)
- **Hugging Face Checkpoints:** [https://huggingface.co/Midnightshark/BReC-DM6L-50M](https://huggingface.co/Midnightshark/BReC-DM6L-50M) & [https://huggingface.co/Midnightshark/BReC-DM6L-50M-Instruct](https://huggingface.co/Midnightshark/BReC-DM6L-50M-Instruct)
- **Live Interactive Demo:** [https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb](https://colab.research.google.com/github/Mid-NIGHTSHARK/BReC-DM6L/blob/main/export/BReC_DM6L_50M_Demo.ipynb)
- **Prior Local Baseline Hardware:** Single Apple Mac Studio M4 Max (MLX)

---

## 1. Research Problem & Architectural Innovation

Modern dense Transformers face two bottlenecks at deployment: linear-in-layers KV-cache explosion and RoPE positional collapse beyond their pretraining window. Conversely, pure linear-attention / state-space models compress memory well but degrade on exact mid-document retrieval.

We developed **`BReC-DM6L`**, a 6-layer untied Dual-Memory Hybrid architecture (`d_model=768`, `n_heads=12`, `n_kv_heads=4`, `d_ffn=3584` at `50M` scale) combining:
1. **Local Sliding-Window Layers (`local_0`, `local_1`, `local_2`, `local_3`):** `Canon-k4` causal depthwise conv + `SWA-128` RoPE attention + `ReLU²` FFN with `V0` residual mixing.
2. **Fast Associative Memory Prelude (`FG2-GDN+`):** Decoupled 8-head Gated DeltaNet (`fg2_d_head=32`) inserted between `local_0` and `local_1`.
3. **Shared-KV `Global-NoPE SSMax-Sink` Core (`global_0`, `global_1`):** Only one shared global KV pair across all 6 layers, using NoPE + learnable attention sinks + logarithmic `SSMax` scaling (`alpha * log(n)`) for zero-shot length extrapolation.
4. **Compositional `CharHead-16k`:** Digit-atomic `MorphChar-16384` vocabulary + byte-level residual gated by a bounded `char_alpha = 2 * sigmoid(char_alpha_logit)` (plus `1e-4` Z-loss), which we proved eliminates BF16 tied-head divergence at `50M` scale.

---

## 2. Verified Prior Results (Single Mac Studio M4 Max)

All ablations and scaling runs are complete, reproducible, and already verified on a single workstation:

| Model | Single-Pass Data | Params | 8 KB KV Cache | Code 2K Full | Code 8K (`512KB`) | Code 16K (`8×`) | Edu 2K Full | Algo ID (`0`-Leak) | BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0-Standard-18M` (1:1 Dense Control) | `503 MB` | `18.62M` | `14,456 KB` | `0.7557` | `1.4607` *(collapse)* | — | `1.3360` | `75.5%` | `686 tok/s` |
| `BReC-DM6L-18M` (`v0.15.0-18m`) | `503 MB` | `18.65M` | `2,380 KB` | `0.7305` | `0.6172` | `0.6007` | `1.3220` | `83.5%` | `1,051 tok/s` |
| **`BReC-DM6L-50M` (`v0.16.0`)** | **`1,500 MB`** (`~0.51B` tok) | **`50.61M`** | **`2,233 KB`** | **`0.6147`** | **`0.4825`** | **`0.4597`** | **`1.1801`** | **`99.0%`** | **`833 tok/s`** |

- **Zero-Shot Extrapolation (`<= 2 KB` Training Window):** `BReC-DM6L-18M` (+ SFT v3) achieved **`100.0%` mid-document needle retrieval up to `32 KB` (`16×` train length)** vs `0.0%` for the 1:1 `B0-Standard-18M` RoPE control at `4K/8K`. `BReC-DM6L-50M-Instruct` achieved **`100.0% / 100.0% / 100.0%`** on `Passkey48` (`1K/4K/8K`) and `75.0%` at `16K` while retaining `99.0%` zero-leak algorithmic exact match.
- **Data-Efficient Public Zero-Shot Baselines (`50M` Base @ only `~0.51B` tokens):** `WikiText-103 BPB = 1.4668`, `SciQ = 71.1%` (full 1k), `ARC-Easy = 38.4%` (full 2,376), `WinoGrande = 49.5%` (full 1,267; `51.1%` Instruct), `HellaSwag-1k = 31.2%` (`34.3%` byte-norm), `LAMBADA-1k = 12.2%`, `PIQA-1k = 56.5%`.
- **TPU-Ready Codebase:** We have already ported `BReC-DM6L-50M` to standalone PyTorch (`export/brec_dm6l_torch.py`, zero MLX dependency) with verified FP32 logit parity (`max_abs_diff < 2e-3`) and exact greedy decoding parity against MLX, ready for **TorchTPU / PyTorch-XLA** or JAX execution.

---

## 3. Why We Need Cloud TPUs & Experimental Plan

At `~0.51B` tokens (`~10 tok/param`), our local `50M` run is severely compute-bound compared to `20B`-token open 50M baselines (`40×` more tokens), and scaling to `150M` parameters is infeasible on a single workstation.

- **Requested Allocation:** One `v4-8` (or `v5litepod-8`) Cloud TPU slice for 30 days.
- **Phase 1 (Days 1–5 — TorchTPU Bring-up & Parity):** Validate `export/brec_dm6l_torch.py` + `NorMuon` optimizer + bounded `CharHead-16k` under `torch_xla` / TorchTPU, verifying step-time throughput and numerical stability.
- **Phase 2 (Days 6–15 — `BReC-DM6L-50M` @ `20B` Tokens):** Train `BReC-DM6L-50M` (and a matched 1:1 dense Llama-50M control) on `20B` tokens of FineWeb-Edu + StarCoder/The-Stack + FineMath to establish an apples-to-apples benchmark against `20B`-token 50M open models.
- **Phase 3 (Days 16–25 — `BReC-DM6L-150M` Scaling Study):** Scale Dual-Memory (`d_model=1024`, `8L` with 2 shared `Global-NoPE` layers) to `150M` parameters (`20B` tokens) to test whether bounded `char_alpha` + `SSMax-Sink` maintains `6×` KV savings and `16×–32×` context extrapolation (`32K–64K`) at larger depth/width.
- **Phase 4 (Days 26–30 — Full Open Release):** Evaluate full-split `lm-evaluation-harness` (`ARC-Easy`, `ARC-Challenge`, `PIQA`, `SciQ`, `HellaSwag`, `WinoGrande`, `LAMBADA`), `RULER` (`4K–64K`), and publish all Apache-2.0 checkpoints, logs, and a complete technical paper acknowledging Google TRC.
