# Milestone 49 — Pre-50M Research Sprint: 32 KB Ceiling, Markov OOD CoT, & 50M Hardware Matrix
*Generated: 2026-12-01 21:36:14 (Mac Studio M4 Max)*

## 1. Part A — Extreme Zero-Shot Context Scaling (`BReC-DM6L-18M + SFT v3`, Trained Strictly `<= 2 KB`)

| Context Length | Multiple of Train | Matched 512 KB Code BPB | Matched 512 KB Edu BPB | Hard Mid-Doc Distractor Needle EM | Digit Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1K** | 0.5× | — | — | **100.0%** | 100.0% |
| **2K** | 1× | **0.7960** | 1.3230 | — | — |
| **4K** | 2× | **0.7140** | 1.3092 | **100.0%** | 100.0% |
| **8K** | 4× | **0.6424** | 1.3051 | **100.0%** | 100.0% |
| **16K** | 8× | **0.6007** | 1.3113 | **100.0%** | 100.0% |
| **32K** | 16× | — | — | **100.0%** | 100.0% |

## 2. Part B — Markov Tape-Popping OOD Generalization (`BReC-DM6L-18M`, Trained `1–4` Digits / `1–4` Hops)
- Retention: `Code 2K = 0.7611`, `Edu 2K = 1.3470`, `Distractor Needle 1K/4K/8K = 100.0% / 100.0% / 100.0%`

| Evaluation Tier | POP_ADD EM | POP_MOD EM | POP_TRACE EM | Mean EM |
| :--- | :---: | :---: | :---: | :---: |
| **ID (3–4 digits / 3–4 hops)** | **100.0%** | **100.0%** | **97.5%** | **99.2%** |
| **OOD (6–8 digits / 6–9 hops)** | **0.0%** | **20.0%** | **35.0%** | **18.3%** |
| **EXTREME OOD (10–12 digits / 10–12 hops)** | **0.0%** | **7.5%** | **10.0%** | **5.8%** |

## 3. Part C — `50M` (`CharHead-16k`) & Uncheckpointed `18M` M4 Max Hardware Preflight Matrix

| Candidate Blueprint | Params | Ckpt | Peak RAM | Train Speed | Est. Time / 1.5 GB | 8 KB KV | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DM6L-18M (no_ckpt)** | 18.65M | False | 2.43 GB | 59,469 B/s | **7.01 hrs** | 2,381 KB | **1069 tok/s** (14.1ms) |
| **DM6L-50M d768 6L (no_ck)** | 50.61M | False | 3.60 GB | 33,888 B/s | **12.30 hrs** | 2,407 KB | **928 tok/s** (26.5ms) |
| **DM6L-50M d768 6L (ckpt)** | 50.61M | True | 3.07 GB | 29,494 B/s | **14.13 hrs** | 2,407 KB | **928 tok/s** (26.6ms) |
| **DM6L-50M d896 6L (no_ck)** | 52.75M | False | 3.73 GB | 30,519 B/s | **13.65 hrs** | 4,157 KB | **918 tok/s** (28.0ms) |
| **DM8L-50M d768 8L (no_ck)** | 51.82M | False | 3.91 GB | 29,744 B/s | **14.01 hrs** | 2,553 KB | **797 tok/s** (29.4ms) |
