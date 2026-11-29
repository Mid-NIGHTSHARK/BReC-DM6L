# Rolling Research Baseline (`v0.14.0`)

This file is the single source of truth for our current champion numbers. Every new experiment must be compared directly against the matching data tier below using identical `mc8k_v3` data, byte-normalized BPB, and evaluation scripts.

## 1. Current Champions to Beat

| Tier (Frozen Shard) | Champion Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K | Code 2K (R2) | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K / 8K BPB | Decode R2 / R3 (8 KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **50.33 MB Lab (AMP)** | `BReC-v14-7M` (`M30B Lab B`) | 7.04M | 87,809 B/s | 2.19 GB | 1,276 KB | **1.0795** | 1.0855 | **0.8803** | **1.6455** | **15.0%** | 7.5% | **2.61 / 2.75** | 1,215 / 1,041 tok/s |
| **50.33 MB Fast-R2 Lab** | `BReC-v14-7M R=2` (`M31-C`) | 7.04M | **101,684 B/s** | **1.90 GB** | 1,203 KB | **1.0770** | 1.0770 | 0.8824 | 1.6464 | 7.5% | 5.5% | 2.91 / 3.20 | 1,215 tok/s |
| **251.66 MB Mid (AMP)** | `BReC-v14-7M` (`M32`) | 7.04M | 89,550 B/s | **2.20 GB** | 1,276 KB | **0.8532** | **0.8624** | **0.6507** | **1.4423** | **79.0%** | 16.0% | **2.35 / 2.48** | 1,215 / 1,041 tok/s |
| **503.32 MB Flagship** | `BReC-v13-18M` (`M29B`)* | 18.78M | 47,558 B/s | **1.92 GB** | 3,120 KB | **0.7731** | **0.7811** | **0.5654** | **1.3483** | **84.5%** | 17.5% | 2.96 / 2.87 | 1,242 / 1,027 tok/s |

*\*Pending `18M` upgrade: `BReC-v13-18M` (`M29B`) ran before the 1-D `(1,)` scalar fix and before `FG2-GDN+`. A `BReC-v14-18M` run is expected to break below `0.74` Code 2K, `0.54` Code 8K, and `88%+` Algo ID.*

## 2. Locked Dense Transformer Controls (`251.66 MB`, Identical Muon + Soft-MTP)

| Control Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K / 8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0-Muon-7M` (`mc8k_v3`, 1:1 Iso-Param)** | 6.89M | 218,260 B/s | 4.02 GB | 6,384 KB | 0.9165 | 1.6463 | 1.4864 | 58.0% | 12.5% | 3.83 / 5.48 |
| **`B0-Muon-mc8k` (`mc8k_v3`, 2.3x Larger)** | 15.88M | 122,618 B/s | 4.40 GB | 6,392 KB | 0.8503 | 1.7234 | 1.4164 | 77.5% | 16.5% | 3.55 / 6.97 |
| **`B0-Muon-16k` (`16k BPE`, 2.8x Larger)** | 19.03M | 113,800 B/s | 4.23 GB | 5,768 KB | 0.8715 | 1.4816 | 1.4252 | 39.0% | 16.0% | 2.84 / 8.15 |

## 3. Baseline Promotion Rules

A new architecture (`BReC-v15+`) replaces the baseline ONLY when it:
1. Passes all mandatory pre-flight tests (`0-dim guard`, `causality == 0`, `ckpt grad < 1e-4`, `decode KV parity < 1e-4`, compiled AMP convergence, and `live vs reload < 0.002 BPB`).
2. Beats the current `BReC-v14` champion at the `50.33 MB` lab gate on **at least one primary pillar** (compression BPB, Algo ID/OOD, training compute speed, or KV memory) with **zero major regressions** on the other pillars.
3. Confirms its win at `251.66 MB` (for 7M) or `503.32 MB+` (for 18M/50M), at which point this table is updated and tagged (`v0.15.0-baseline`).

## 4. Promotion History

- `v0.11.0`: `BReC-v11-Final` (Depth-2 Global-NoPE + PARCAE + mx.checkpoint + Anytime)
- `v0.12.1`: `BReC-v12.1` (+ Hoisted SSMax-Sink + 16B CharHead-8k, `3.44 GB` RAM, `3.20` 8K Passkey)
- `v0.13.0`: `BReC-v13` (+ Canon-k4 + V0 Residual + 1/R + NorMuon + Progressive R + FP32-Master AMP)
- `v0.14.0`: `BReC-v14` (+ 1-D AMP-safe scalars + Resumable AMP + Dual-Memory Prelude `FG2-GDN+` + `PARCAE`, 7M @ 252 MB: `0.8532` Code 2K, `0.6507` Code 8K, `1.4423` Edu 2K, `79.0%` Algo ID, `2.35/2.48` Passkey, `2.20 GB` RAM)
