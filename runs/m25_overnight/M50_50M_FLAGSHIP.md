# Milestone 50 — `BReC-DM6L` Scaling Curve (`9M -> 18M -> 50M`, Calibrated `eval_v2`)
*Generated: 2026-12-02 20:05:29 (Mac Studio M4 Max — Identical AMP v2 + Zero-Leak Algo + Matched 512 KB Long Context)*

| Flagship Model | Data | Params | RAM | Train B/s | KV @ 8 KB | Code 2K Full | Code 8K (512KB) | Edu 2K Full | Algo ID (0-Leak) | Algo OOD | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (`v0.15.0`)** | 252 MB | 9.17M | 1.59 GB | 97,530 | **1203 KB** | **0.8353** | **0.7053** | **1.4233** | **80.0%** | **22.5%** | **1062 tok/s** (9.8ms) |
| **B0-Standard-18M (1:1 Dense Control)** | 503 MB | 18.62M | 2.69 GB | 121,447 | **14456 KB** | **0.7557** | **1.4607** | **1.3360** | **75.5%** | **18.5%** | **686 tok/s** (9.3ms) |
| **BReC-DM6L-18M (`v0.15.0-18m`)** | 503 MB | 18.65M | 2.12 GB | 64,602 | **2380 KB** | **0.7305** | **0.6172** | **1.3220** | **83.5%** | **20.0%** | **1051 tok/s** (14.1ms) |
| **BReC-DM6L-50M (`M50` Flagship)** | 1,500 MB | 50.61M | 3.92 GB | 42,981 | **2233 KB** | **0.6147** | **0.4825** | **1.1801** | **99.0%** | **16.0%** | **833 tok/s** (23.2ms) |
