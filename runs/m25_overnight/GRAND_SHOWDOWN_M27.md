# Milestone 27 — Complete 100% Symmetric Muon Grand Showdown Report
*Generated: 2026-11-27 19:30:00 (Mac Studio M4 Max — Zero Optimizer, Tokenizer, or Param-Count Confounders)*

| Model (ALL Identical Muon+AdamW+Soft-MTP) | Data | Params | RAM | Speed B/s | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Algo OOD | Passkey 1K/8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Muon-7M (mc8k_v3, 1:1 Iso-Param)** | 252 MB | 6.89M | 4.02 GB | 218,260 | 6,384 KB | **0.9165** | 1.0570 | **1.6463** | 1.4864 | **58.0%** | 12.5% | 3.83 / 5.48 |
| **BReC-v11-Final-7M (FP32)** | 252 MB | 6.81M | 3.69 GB | 108,349 | 1,224 KB | **0.8705** | 0.7627 | **0.6739** | 1.4549 | **82.0%** | 13.5% | 2.94 / 3.82 |
| **BReC-v12.1-7M (SSMax-Sink, FP32)** | 252 MB | 6.83M | 3.44 GB | 106,678 | 1,224 KB | **0.8681** | 0.7613 | **0.6671** | 1.4535 | **76.5%** | 17.0% | 2.98 / 3.20 |
| **B0-Muon-mc8k (15.88M, 2.3x Larger)** | 252 MB | 15.88M | 4.40 GB | 122,618 | 6,392 KB | **0.8503** | 1.0725 | **1.7234** | 1.4164 | **77.5%** | 16.5% | 3.55 / 6.97 |
| **B0-Muon-16k (19.03M, 2.8x Larger)** | 252 MB | 19.03M | 4.23 GB | 113,800 | 5,768 KB | **0.8715** | 0.9571 | **1.4816** | 1.4252 | **39.0%** | 16.0% | 2.84 / 8.15 |
| **BReC-v11-Final-18M (503 MB Ref)** | 503 MB | 17.75M | 4.36 GB | 66,570 | 1,224 KB | **0.7775** | 0.6903 | **0.6143** | 1.3632 | **82.0%** | 18.5% | 2.89 / 4.12 |
