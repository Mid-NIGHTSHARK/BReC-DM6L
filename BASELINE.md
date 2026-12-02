# Rolling Research Baseline (`v0.16.0`)

This file is the single source of truth for our current champion numbers under the calibrated `eval_v2` harness (`brec/eval_v2.py`: matched 512 KB 2K/4K/8K, 0-leak `eval_algo_id_clean.json`, 48-trial `passkey_v2`, compiled BF16 static decode) and repaired `amp_trainer_v2.py` (3-way `wd=0.0` on 1-D params + 100% shuffled epoch packing).

## 0. Flagship `50M` (`1,500 MB` `mix_1500mb` + `CharHead-16k`) Scaling Champion

| Flagship Model | Data | Params | Peak RAM | Train Speed | KV @ 8 KB | Code 2K Full | Code 8K (512 KB) | Code 16K (512 KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BReC-DM6L-50M` (`M50B`, `v0.16.0-50m-flagship`)** | 1,500 MB | 50.61M | 3.92 GB | 42,981 B/s | **2,233 KB** | **0.6147** | **0.4825** | **0.4597** | **1.1801** | **99.0%** | 16.0% | **833 tok/s** (23.2ms) |

Public Zero-Shot (`M51`, `BReC-DM6L-50M Base`): `WT103 BPB = 1.4668`, `ARC-Easy = 38.4%`, `SciQ = 71.1%`, `WinoGrande = 49.5%`, `LAMBADA-1k = 12.2%`, `HellaSwag-1k = 31.2%`, `PIQA-1k = 56.5%`. `50M-Instruct` (`SFT v4`) hits `100%` Passkey48 (`1K/4K/8K`) and `99.0%` `0-Leak Algo ID`.

## 1. Current Champions to Beat (`251.66 MB` Calibrated `eval_v2` Tier)

| Tier / Champion Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K Full | Code 2K->8K (512 KB) | Edu 2K Full | Algo ID Clean (0-Leak) | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Flagship `v0.15.0`: `BReC-DM6L-9M` (`M44`, 6L Untied DualMem)** | 9.17M | **97,530 B/s** | **1.59 GB** | **1,203 KB** | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** | **22.5%** | 2.60/2.72 | **1,062 tok/s** (9.8ms) |
| **7M Compact Tier `v0.14.1`: `BReC-v14-Clean-7M` (`M42`, Tied R=3)** | 7.04M | 88,453 B/s | 2.17 GB | 1,276 KB | 0.8475 | 0.8606->**0.7045** (-0.1561) | 1.4401 | 78.0% (CD: 79.5%) | 12.0% | **2.21/2.31** | R2:1,214 / R3:1,047 tok/s (14.5ms) |

## 1B. Flagship `18M` (`503.32 MB`) Calibrated `eval_v2` Tier

| Model (`503.32 MB` `mix_500mb`, AMP v2 + `eval_v2`) | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K Full | Code 2K->8K (512 KB) | Edu 2K Full | Algo ID (0-Leak 500M) | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BReC-DM6L-18M` (`M47A`, `v0.15.0-18m-flagship`)** | 18.65M | **64,602 B/s** | 2.12 GB | **2,380 KB** | **0.7305** | 0.7672->**0.6172** (-0.1500) | **1.3220** | **83.5%** (`100%` add/vtrace) | **20.0%** | 2.19/2.30 | **1,051 tok/s** (14.1ms) |
| `B0-Standard-18M` (`M47B`, 1:1 Dense RoPE+SwiGLU Control) | 18.62M | 121,447 B/s | 2.69 GB | 14,456 KB | 0.7557 | 0.7939->1.4607 (+0.6668) | 1.3360 | 75.5% (`26.9%` mod) | 18.5% | 2.41/4.90 | 686 tok/s (9.3ms) |

## 1C. Post-Trained Zero-Shot 4× Retrieval Proof (`M48`, Trained Strictly `<= 2 KB` Context)

| Post-Trained Model (`18.6M`, 1,500 steps SFT v3 + 45% Replay) | Code 2K | Code 8K (512 KB) | Passkey48 EM (1K / 4K / 8K) | Mid-Doc Distractor Needle EM (1K / 4K / 8K) | Base 0-Leak 500M Algo ID |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BReC-DM6L-18M + SFT v3` (Dual-Memory)** | 0.7549 | **0.6424** | **91.7% / 79.2% / 93.8%** | **100.0% / 100.0% / 100.0%** | **85.5%** |
| `B0-Standard-18M + SFT v3` (RoPE+SwiGLU) | 0.7860 | 1.5156 | 81.2% / 0.0% / 0.0% | 100.0% / 0.0% / 0.0% | 77.5% |

Extreme Context Ceiling (`M49`): `BReC-DM6L-18M + SFT v3` holds `100.0%` Mid-Doc Distractor Needle EM at `16 KB` (`8×`) and `32 KB` (`16×`) with matched `512 KB` Code BPB reaching `0.6007` at `16 KB`.
| `BReC-v13-18M` (Legacy M29B Ref*) | 18.78M | 47,558 B/s | 1.92 GB | 3,120 KB | 0.7731 | 0.5654* (64KB) | 1.3483 | 84.5%* (legacy) | 17.5% | 2.96/2.87 | R3:1,027 tok/s |

## 2. Locked Fair Non-Looped Dense Controls (`251.66 MB`, Identical AMP v2 + NorMuon + `wd=0.0` + Epoch Packing)

| Control Model | Params | Train Speed | Peak RAM | KV @ 8 KB | Code 2K Full | Code 2K->8K (512 KB) | Edu 2K Full | Algo ID Clean (0-Leak) | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FairHybrid-8L-7M` (No FG2, Iso-Param) | 6.90M | **111,204 B/s** | **1.53 GB** | 1,248 KB | 0.8689 | 0.8870->0.7321 (-0.1549) | 1.4573 | 75.5% | 17.0% | 2.92/3.02 | 956 tok/s (7.7ms) |
| `FairHybrid-8L-7M + FG2` (1:1 Iso-Param DualMem) | 7.04M | 104,536 B/s | 1.67 GB | 1,264 KB | 0.8637 | 0.8793->0.7275 (-0.1518) | 1.4532 | 73.0% | 15.0% | **1.83/2.20** | 915 tok/s (9.4ms) |
| `FairHybrid-8L-11M` (No FG2, Untied Twin) | 11.24M | 85,438 B/s | 1.79 GB | 1,260 KB | 0.8247 | 0.8475->0.6961 (-0.1514) | 1.4109 | 70.0% | 13.0% | 3.46/3.71 | 916 tok/s (10.2ms) |
| `FairHybrid-8L-11M + FG2` (8L Untied DualMem) | 11.44M | 80,773 B/s | 2.06 GB | 1,276 KB | **0.8212** | 0.8411->**0.6898** (-0.1513) | **1.4084** | 78.0% | 16.5% | 2.58/2.92 | 916 tok/s (11.9ms) |
| `B0-Muon-7M` (Legacy FP32 RoPE Ref) | 6.89M | 218,260 B/s | 4.02 GB | 7,228 KB | 0.9165 | 0.9419->1.6845 (+0.7426) | 1.4864 | 59.0% | 12.5% | 3.81/5.61 | 998 tok/s (4.7ms) |
| `B0-Muon-mc8k` (Legacy FP32 RoPE Ref) | 15.88M | 122,618 B/s | 4.40 GB | 7,228 KB | 0.8503 | 0.8763->1.7895 (+0.9132) | 1.4164 | 76.5% | 16.5% | 3.56/6.84 | 918 tok/s (7.7ms) |

## 3. Baseline Promotion Rules

1. Mandatory pre-flight tests: 0-dim guard, strict causality (`<1e-5`), checkpoint grad parity (`<1e-4`), compiled StaticEngine parity (`<1e-4`), zero NorMuon leaks, and live-vs-reload parity (`<0.002 BPB`).
2. **No Single-Seed 50 MB Promotions:** Any candidate must confirm its win at `>= 125 MB` and win head-to-head at `251.66 MB` under `eval_v2` against `v0.15.0-baseline` and our Fair Dense Hybrid controls.
3. No Passkey vetoes while all models remain at chance (`0%` EM / `~10%` digit accuracy); promote on real compression, 0-leak reasoning, memory, and compiled wall-clock compute.

## 4. Promotion History

- `v0.11.0`: `BReC-v11-Final` (Depth-2 Global-NoPE + PARCAE + mx.checkpoint + Anytime)
- `v0.12.1`: `BReC-v12.1` (+ Hoisted SSMax-Sink + 16B CharHead-8k)
- `v0.13.0`: `BReC-v13` (+ Canon-k4 + V0 Residual + 1/R + NorMuon + Progressive R + FP32-Master AMP)
- `v0.14.0`: `BReC-v14` (+ 1-D AMP-safe scalars + Resumable AMP + Dual-Memory Prelude `FG2-GDN+` + `PARCAE`)
- `v0.14.1`: `BReC-v14-Clean` (+ `amp_trainer_v2` 3-way `wd=0.0` + 100% Shuffled Epoch Packing + calibrated `eval_v2` + `B0-Fair-Hybrid` controls)
- `v0.15.0`: `BReC-DM6L-9M` (`M44`, Fast 6-Layer Untied Dual-Memory Hybrid: Prelude `FG2-GDN+` + Depth-2 Global-NoPE SSMax-Sink + 4x SWA-128 + Canon-k4 + V0 + 16B CharHead-8k; `0.8353` Code 2K, `1.4233` Edu 2K, `80.0%` 0-Leak Algo ID, `22.5%` Algo OOD, `1.59 GB` RAM, `97.5K B/s`, `1,203 KB` KV, `1,062 tok/s` decode)
