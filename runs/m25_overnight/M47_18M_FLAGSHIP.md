# Milestone 47 — Complete 1:1 `18M` (`503.32 MB`) Flagship Showdown (Calibrated `eval_v2`)
*Generated: 2026-12-01 20:41:07 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + 100% Epoch Packing + Zero-Leak 500M Algo)*

| Flagship Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (`v0.15.0`)** | 252 MB | 9.17M | 1.59 GB | 97,530 | 1203 KB | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** | 22.5% | 2.60/2.72 | 1062 tok/s (9.8ms) |
| `BReC-v13-18M` (Legacy M29B Ref*) | 503 MB | 18.78M | 1.92 GB | 47,558 | 3120 KB | **0.7731** | 0.5654* (64KB) | **1.3483** | 84.5%* (legacy) | 17.5% | 2.96/2.87 | R3:1027 tok/s |
| **B0-Standard-18M (1:1 Dense RoPE+SwiGLU)** | 503 MB | 18.62M | 2.69 GB | 121,447 | **14456 KB** | **0.7557** | 0.7939->**1.4607** (+0.6668) | **1.3360** | **75.5%** | **18.5%** | 2.41/4.90 | **686 tok/s** (9.3ms) |
| **BReC-DM6L-18M (v0.15.0-18m Flagship)** | 503 MB | 18.65M | 2.12 GB | 64,602 | **2380 KB** | **0.7305** | 0.7672->**0.6172** (-0.1500) | **1.3220** | **83.5%** | **20.0%** | 2.19/2.30 | **1051 tok/s** (14.1ms) |
