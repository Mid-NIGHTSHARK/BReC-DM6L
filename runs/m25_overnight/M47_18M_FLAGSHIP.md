# Milestone 47A — Flagship `BReC-DM6L-18M` (`503.32 MB`) Scale-Up Report (Calibrated `eval_v2`)
*Generated: 2026-12-01 19:21:53 (Mac Studio M4 Max — AMP v2 + Zero-Leak 500M Algo + Matched 512 KB Long Context)*

| Flagship Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K Full | Code 8K (512KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | PK48 1K/8K EM (BPB) | Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (`v0.15.0`)** | 252 MB | 9.17M | 1.59 GB | 97,530 | 1203 KB | **0.8353** | 0.7053 | **1.4233** | **80.0%** | 22.5% | 0%/0% (2.60/2.72) | 1062 tok/s (9.8ms) |
| `BReC-v13-18M` (Legacy M29B Ref*) | 503 MB | 18.78M | 1.92 GB | 47,558 | 3120 KB | **0.7731** | 0.5654* (64KB) | **1.3483** | 84.5%* (legacy) | 17.5% | 0%/0% (2.96/2.87) | R3:1027 tok/s |
| **BReC-DM6L-18M (M47A Flagship)** | 503 MB | 18.65M | 2.12 GB | 64,602 | 2380 KB | **0.7305** | **0.6172** | **1.3220** | **83.5%** | **20.0%** | 0.0%/0.0% (2.19/2.30) | **1051 tok/s** (14.1ms) |
