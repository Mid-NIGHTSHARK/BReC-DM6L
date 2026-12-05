# Milestone 60 — BReC-DM6L-v2.4 Zero-KV Component Polish @ 251.66 MB (Calibrated `eval_v2`)
*Generated: 2026-12-05 17:06:10 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | SSMax | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (v0.15.0 Baseline)** | 9.17M | 1.59 GB | 97,530 | 0.252 | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** (mod:45%) | **22.5%** (vt:34%) | 2.60/2.72 | 1062 tok/s (1203 KB, 9.8ms) |
| **M58-A: DM6L-v2 (v0.17.0 Locked Champion)** | 14.13M | 1.95 GB | 101,099 | 0.242 | **0.8196** | 0.8440->0.6925 (-0.1515) | **1.4101** | **83.0%** (mod:49%) | **30.5%** (vt:68%) | 2.45/2.57 | 896 tok/s (1205 KB, 10.2ms) |
| **M60-A: DM6L-v2 + FG2 QKV ShortConv-k4** | 14.13M | 2.01 GB | 100,497 | 0.256 | **0.8176** | 0.8407->0.6894 (-0.1513) | **1.4096** | **79.0%** (mod:39%) | **16.0%** (vt:23%) | 2.24/2.56 | 912 tok/s (1208 KB, 15.4ms) |
| **M60-B: DM6L-v2 + Iso-Param Dual-Depth Engram (g2+g4)** | 14.13M | 2.03 GB | 97,951 | 0.256 | **0.8194** | 0.8427->0.6890 (-0.1537) | **1.4141** | **83.0%** (mod:49%) | **38.5%** (vt:89%) | 2.42/2.67 | 904 tok/s (1208 KB, 10.3ms) |
