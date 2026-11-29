# Rolling Research Baseline (`v0.13.0`)

This file is the single source of truth for our current champion numbers. Every new experiment must be compared directly against the matching data tier below using identical `mc8k_v3` data, byte-normalized BPB, and evaluation scripts.

## 1. Current Champions to Beat

| Tier (Frozen Shard) | Champion Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K | Code 2K (R2) | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K / 8K BPB | Decode R2 / R3 (8 KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **50.33 MB Lab** | `BReC-v13-7M` (`M28B`) | 6.84M | 113,001 B/s | 3.72 GB (FP32) | 1,260 KB | **1.0888** | 1.1043 | **0.8869** | **1.6546** | 6.0%* | 8.5% | 3.39 / 3.82 | 1,251 / 1,084 tok/s |
| **251.66 MB Mid** | `BReC-v13-7M` (`M29A`) | 6.84M | 112,966 B/s | 3.73 GB (FP32) | 1,260 KB | **0.8634** | 0.8863 | **0.6571** | **1.4510** | 60.0%* | 11.0% | **2.51 / 2.02** | 1,297 / — tok/s |
| **503.32 MB Flagship** | `BReC-v13-18M` (`M29B`) | 18.78M | 47,558 B/s | **1.92 GB** (AMP) | 3,120 KB | **0.7731** | **0.7811** | **0.5654** | **1.3483** | **84.5%** | 17.5% | 2.96 / 2.87 | 1,242 / 1,027 tok/s |

*\*Note: M28B/M29A used a 25/25/50 progressive ramp (starving R=3 of early high-LR steps); switching to `10/10/80` + gentle anytime (`0.04/0.08`) in M29B lifted Algo ID to `84.5%`. Also note M29B trained with `char_alpha`/`step_scale` inadvertently clamped to `~0.044` by MLX's 0-dim BF16 compile bug — fixing to 1-D `(1,)` arrays is the immediate baseline-beating fix.*

## 2. Locked Dense Transformer Controls (`251.66 MB`, Identical Muon + Soft-MTP)

| Control Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K / 8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0-Muon-7M` (`mc8k_v3`, 1:1 Iso-Param)** | 6.89M | 218,260 B/s | 4.02 GB | 6,384 KB | 0.9165 | 1.6463 | 1.4864 | 58.0% | 12.5% | 3.83 / 5.48 |
| **`B0-Muon-mc8k` (`mc8k_v3`, 2.3x Larger)** | 15.88M | 122,618 B/s | 4.40 GB | 6,392 KB | 0.8503 | 1.7234 | 1.4164 | 77.5% | 16.5% | 3.55 / 6.97 |
| **`B0-Muon-16k` (`16k BPE`, 2.8x Larger)** | 19.03M | 113,800 B/s | 4.23 GB | 5,768 KB | 0.8715 | 1.4816 | 1.4252 | 39.0% | 16.0% | 2.84 / 8.15 |

## 3. Baseline Promotion Rules

A new architecture (`BReC-v14+`) replaces the baseline ONLY when it:
1. Passes all 4 mandatory pre-flight tests (`causality == 0`, `ckpt grad < 1e-4`, `decode KV parity < 1e-5`, compiled convergence).
2. Beats the current champion at the `50.33 MB` lab gate on **at least one primary pillar** (compression BPB, Algo ID/OOD, training speed, or KV memory) with **zero major regressions** on the other pillars.
3. Confirms its win at `251.66 MB` (for 7M) or `503.32 MB+` (for 18M/50M), at which point this table is updated and tagged (`v0.14.0-baseline`).

## 4. Promotion History

- `v0.11.0`: `BReC-v11-Final` (Depth-2 Global-NoPE + PARCAE + mx.checkpoint + Anytime)
- `v0.12.1`: `BReC-v12.1` (+ Hoisted SSMax-Sink + 16B CharHead-8k, `3.44 GB` RAM, `3.20` 8K Passkey)
- `v0.13.0`: `BReC-v13` (+ Canon-k4 + V0 Residual + 1/R + NorMuon + Progressive R + FP32-Master AMP, `0.5654` 8K Code, `84.5%` Algo ID, `1.92 GB` RAM)
