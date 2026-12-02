# BReC-DM6L-50M Technical Report

**Model:** `BReC-DM6L-50M` (`50,610,529` parameters, `mc16k_v1` MorphChar-16384 tokenizer)  
**Tag:** `v0.16.0-50m-flagship`  
**License:** Apache-2.0

---

## 1. Architecture Summary

`BReC-DM6L-50M` is a 6-layer Byte-Recurrent Dual-Memory Hybrid Transformer:
- **Embeddings & Output Head:** Tied `16,384`-token `MorphChar-16384` (`mc16k_v1`) embedding + byte-level `CharHead-16k` residual with bounded `char_alpha = 2 * sigmoid(char_alpha_logit)` and `V0` residual (`v0_mix`) on attention layers.
- **Layers 0–3 (`FG2-GDN+` + `SWA-128`):** Decoupled 8-head Gated DeltaNet (`fg2_d_head=32`) with `Canon-k4` causal depthwise convolution, `ReLU²` MLP (`d_ffn=3584`), and 128-token Sliding Window Attention (`12` Q heads, `4` KV heads, RoPE `base=10000`).
- **Layers 4–5 (`Global-NoPE SSMax-Sink`):** Full-context NoPE attention with learnable attention sink and `SSMax` scaling (`alpha * log(n)`) for length generalization.

---

## 2. Pretraining (`Milestone 50B`, 1,500 MB Disjoint Corpus)

Trained on `data/mix_1500mb` (`mc16k_v1`) with `amp_trainer_v2` (BF16 + FP32 master weights, Z-loss `1e-4`, NaN/spike circuit-breaker):

| Metric | Value |
|---|---|
| Parameters | `50,610,529` |
| `val_bpb` (1500 MB) | `1.0033` |
| `val_ppl` | `12.69` |
| Zero-shot `1K -> 32K` Retrieval | `100.0%` |

---

## 3. Public Zero-Shot Benchmarks (`Milestone 51`)

Evaluated with `brec/public_eval.py` on **1,000-item subsets** (`LAMBADA-1k`, `HellaSwag-1k`, `PIQA-1k`) with `global_cap=16384` (note: subset evaluations are faster/smaller than full-split leaderboards):

| Benchmark (1,000-item subset) | Metric | Result |
|---|---|---|
| `LAMBADA-1k` | Next-word accuracy | `25.00%` |
| `HellaSwag-1k` | Length-norm accuracy | `29.10%` |
| `PIQA-1k` | Length-norm accuracy | `56.70%` |

---

## 4. Post-Training (`SFT v4` Interactive Q&A)

Fine-tuned from `27_brec_dm6l_50m_1500m` into `28_brec_dm6l_50m_sftv4` (`BReC-DM6L-50M-Instruct`) using `brec/posttrain_v4_qa.py`:
- **32K Retrieval:** `100.0%` at `1K`, `4K`, `8K`, `16K`, and `32K` (with `global_cap=16384`; `32K` tail evaluated in `eval_v2` / `posttrain_v4_qa`).
- **Caveat:** `_BUILTIN_SYSTEMS_QA` prompts are in-distribution sanity checks for assistant formatting (`### User` / `### Assistant` / `### End`), not held-out unseen benchmarks.

---

## 5. Portable PyTorch Export

`export/brec_dm6l_torch.py` and `export/convert_mlx_to_torch.py` provide an exact mathematical port of `BReCDM6L50MModel` and `StaticBReCDM6LEngine` to standalone PyTorch + `safetensors`, verified against MLX logits (`max_abs_diff < 2e-3`, `mean_abs_diff < 2e-4`) and greedy token parity.
