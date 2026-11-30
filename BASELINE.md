# Rolling Research Baseline (`v0.14.1`)

This file is the single source of truth for our current champion numbers under the calibrated `eval_v2` harness (`brec/eval_v2.py`: matched 512 KB 2K/4K/8K, 0-leak `eval_algo_id_clean.json`, 48-trial `passkey_v2`, compiled BF16 static decode) and repaired `amp_trainer_v2.py` (3-way `wd=0.0` on 1-D params + 100% shuffled epoch packing).

## 1. Current Champions to Beat (`251.66 MB` Calibrated `eval_v2` Tier)

| Champion Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K Full | Code 2K->8K (512 KB) | Edu 2K Full | Algo ID Clean (0-Leak) | Algo OOD | PK48 1K/8K EM (BPB) | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BReC-v14-Clean-7M` (`M42`, `v0.14.1`)** | 7.04M | 88,453 B/s | 2.17 GB | 1,276 KB | **0.8475** | 0.8606->**0.7045** (-0.1561) | **1.4401** | **78.0%** (LoopCD: 79.5%) | 12.0% | 0%/0% (2.21/2.31) | **R2:1,214 / R3:1,047 tok/s** (14.5ms) |
| `BReC-v14-7M` (`M32`, `v0.14.0` Ref) | 7.04M | 89,550 B/s | 2.20 GB | 1,276 KB | 0.8532 | 0.8663->0.7111 (-0.1552) | 1.4423 | 76.5% (LoopCD: 79.0%) | 16.0% | 0%/0% (2.40/2.33) | R2:1,233 / R3:1,058 tok/s (12.7ms) |

## 2. Locked Fair Non-Looped Dense Controls (`251.66 MB`, Identical AMP v2 + NorMuon + `wd=0.0` + Epoch Packing)

| Control Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K Full | Code 2K->8K (512 KB) | Edu 2K Full | Algo ID Clean (0-Leak) | Algo OOD | PK48 1K/8K EM (BPB) | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0-Fair-Hybrid-7M` (1:1 Iso-Param)** | 6.90M | **111,204 B/s** | **1.53 GB** | 1,248 KB | 0.8689 | 0.8870->0.7321 (-0.1549) | 1.4573 | 75.5% | 17.0% | 0%/0% (2.92/3.02) | 956 tok/s (7.7ms) |
| **`B0-Fair-Hybrid-11M` (Exact Untied Twin)** | 11.24M | 85,438 B/s | **1.79 GB** | 1,260 KB | **0.8247** | 0.8475->**0.6961** (-0.1514) | **1.4109** | 70.0% | 13.0% | 0%/0% (3.46/3.71) | 916 tok/s (10.2ms) |
| `B0-Muon-7M` (Legacy FP32 RoPE Ref) | 6.89M | 218,260 B/s | 4.02 GB | 7,228 KB | 0.9165 | 0.9419->1.6845 (+0.7426) | 1.4864 | 59.0% | 12.5% | 0%/0% (3.81/5.61) | 998 tok/s (4.7ms) |
| `B0-Muon-mc8k` (Legacy FP32 RoPE Ref) | 15.88M | 122,618 B/s | 4.40 GB | 7,228 KB | 0.8503 | 0.8763->1.7895 (+0.9132) | 1.4164 | 76.5% | 16.5% | 0%/0% (3.56/6.84) | 918 tok/s (7.7ms) |

## 3. Baseline Promotion Rules (Updated M41/M42)

1. Mandatory pre-flight tests: 0-dim guard, strict causality (`<1e-5`), checkpoint grad parity (`<1e-4`), compiled StaticEngine parity (`<1e-4`), zero NorMuon leaks, and live-vs-reload parity (`<0.002 BPB`).
2. **No Single-Seed 50 MB Promotions:** Any candidate must confirm its win at `>= 125 MB` and win head-to-head at `251.66 MB` under `eval_v2` against both `v0.14.1-baseline` and the Fair Dense Hybrid controls.
3. No Passkey vetoes while all models remain at chance (`0%` EM / `~10%` digit accuracy); promote on real compression, 0-leak reasoning, memory, and compiled wall-clock compute.

## 4. Promotion History

- `v0.11.0`: `BReC-v11-Final` (Depth-2 Global-NoPE + PARCAE + mx.checkpoint + Anytime)
- `v0.12.1`: `BReC-v12.1` (+ Hoisted SSMax-Sink + 16B CharHead-8k)
- `v0.13.0`: `BReC-v13` (+ Canon-k4 + V0 Residual + 1/R + NorMuon + Progressive R + FP32-Master AMP)
- `v0.14.0`: `BReC-v14` (+ 1-D AMP-safe scalars + Resumable AMP + Dual-Memory Prelude `FG2-GDN+` + `PARCAE`)
- `v0.14.1`: `BReC-v14-Clean` (+ `amp_trainer_v2` 3-way `wd=0.0` + 100% Shuffled Epoch Packing + calibrated `eval_v2` + `B0-Fair-Hybrid` controls; `0.8475` Code 2K, `0.7045` 512KB Code 8K, `1.4401` Edu 2K, `78.0%` 0-Leak Algo ID, `1,214/1,047` tok/s)
