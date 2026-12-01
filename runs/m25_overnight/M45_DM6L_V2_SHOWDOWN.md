# Milestone 45 — BReC-DM6L Frontier Upgrades @ 251.66 MB (Calibrated `eval_v2`)
*Generated: 2026-12-01 15:55:48 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-v14-Clean-7M (v0.14.1 7M Compact Tier)** | 7.04M | 2.17 GB | 88,453 | **0.8475** | 0.8606->0.7045 (-0.1561) | **1.4401** | **78.0%** | 12.0% | 2.21/2.31 | R2:1214 / R3:1047 tok/s (1276 KB, 14.5ms) |
| **BReC-DM6L-9M (v0.15.0 Baseline)** | 9.17M | 1.59 GB | 97,530 | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** | 22.5% | 2.60/2.72 | 1062 tok/s (1203 KB, 9.8ms) |
| **BReC-DM6L-WideFFN-11M (6L, d_ffn=1408)** | 10.94M | 1.67 GB | 90,804 | **0.8243** | 0.8468->0.6927 (-0.1541) | **1.4119** | **75.5%** | 15.5% | 2.46/2.63 | 1063 tok/s (1203 KB, 10.2ms) |
| **BReC-DM6L-DualFG2-9.4M (6L, 2-Hop FG2)** | 9.37M | 1.73 GB | 89,668 | **0.8341** | 0.8515->0.7008 (-0.1507) | **1.4198** | **77.5%** | 14.0% | 2.56/2.77 | 1030 tok/s (1219 KB, 11.7ms) |
| **FairHybrid-8L-11M + FG2 (8L Ref)** | 11.44M | 2.06 GB | 80,773 | **0.8212** | 0.8411->0.6898 (-0.1513) | **1.4084** | **78.0%** | 16.5% | 2.58/2.92 | 916 tok/s (1276 KB, 11.9ms) |
