# Milestone 54 — BReC-DM6L-v2 Component Shootout @ 251.66 MB (Calibrated `eval_v2`)
*Generated: 2026-12-03 18:45:30 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | SSMax | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (v0.15.0 Locked Baseline)** | 9.17M | 1.59 GB | 97,530 | 0.252 | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** | 22.5% | 2.60/2.72 | 1062 tok/s (1203 KB, 9.8ms) |
| **FairHybrid-8L-11M + FG2 (8L Reference)** | 11.44M | 2.06 GB | 80,773 | 0.327 | **0.8212** | 0.8411->0.6898 (-0.1513) | **1.4084** | **78.0%** | 16.5% | 2.58/2.92 | 916 tok/s (1276 KB, 11.9ms) |
| **M54-A: DM6L-9M + Delta-AttnRes (No V0)** | 9.18M | 2.69 GB | 73,927 | 0.267 | **0.8327** | 0.8564->0.7003 (-0.1561) | **1.4215** | **75.5%** | 13.5% | 2.51/2.67 | 825 tok/s (1203 KB, 16.6ms) |
| **M54-B: DM6L-9M + FG2-GDN2-Neg** | 9.26M | 1.61 GB | 94,529 | 0.251 | **0.8362** | 0.8572->0.7036 (-0.1536) | **1.4248** | **84.0%** | 33.0% | 2.73/2.85 | 1072 tok/s (1203 KB, 9.9ms) |
| **M54-C: DM6L-9M + Engram-Lite (d_ffn=768)** | 12.85M | 1.65 GB | 96,435 | 0.256 | **0.8282** | 0.8542->0.7007 (-0.1535) | **1.4199** | **82.5%** | 23.5% | 3.00/3.30 | 985 tok/s (1205 KB, 13.7ms) |
