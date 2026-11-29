# Milestone 25B — 100% Symmetric Muon-vs-Muon Grand Showdown Report
*Generated: 2026-11-27 07:16:59 (Mac Studio M4 Max — Zero Optimizer or Tokenizer Confounders)*

| Model (ALL Identical Muon+AdamW+Soft-MTP) | Data | Params | RAM | KV @ 8 KB | Code 2K | Code 4K | Code 8K | Edu 2K | Algo ID | Add EM | Algo OOD | Passkey 1K/8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Muon (16k BPE, Fixed)** | 252 MB | 19.03M | 4.23 GB | 5,768 KB | **0.8715** | 0.9571 | **1.4816** | 1.4252 | **39.0%** | 0.0% | 16.0% | 2.84 / 8.15 |
| **B0-Muon-mc8k (mc8k_v3, Fixed)** | 252 MB | 15.88M | 4.40 GB | 6,392 KB | **0.8503** | 1.0725 | **1.7234** | 1.4164 | **77.5%** | 100.0% | 16.5% | 3.55 / 6.97 |
| **BReC-v11-Final-7M (FP32)** | 252 MB | 6.81M | 3.69 GB | 1,224 KB | **0.8705** | 0.7627 | **0.6739** | 1.4549 | **82.0%** | 100.0% | 13.5% | 2.94 / 3.82 |
| **BReC-v11-Final-18M (BF16)** | 503 MB | 17.75M | 4.36 GB | 1,224 KB | **0.7775** | 0.6903 | **0.6143** | 1.3632 | **82.0%** | 100.0% | 18.5% | 2.89 / 4.12 |
