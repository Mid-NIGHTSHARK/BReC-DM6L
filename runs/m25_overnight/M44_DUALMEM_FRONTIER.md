# Milestone 44 — Complete Dual-Memory Pareto Frontier @ 251.66 MB (Calibrated `eval_v2`)
*Generated: 2026-12-01 12:32:29 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FairHybrid-8L-7M (No FG2)** | 6.90M | 1.53 GB | 111,204 | **0.8689** | 0.8870->0.7321 (-0.1549) | **1.4573** | **75.5%** | 17.0% | 2.92/3.02 | 956 tok/s (1248 KB, 7.7ms) |
| **FairHybrid-8L-7M + FG2 (1:1 Iso-Param DualMem)** | 7.04M | 1.67 GB | 104,536 | **0.8637** | 0.8793->0.7275 (-0.1518) | **1.4532** | **73.0%** | 15.0% | 1.83/2.20 | 915 tok/s (1264 KB, 9.4ms) |
| **BReC-v14-Clean-7M (v0.14.1 Tied R=3 Baseline)** | 7.04M | 2.17 GB | 88,453 | **0.8475** | 0.8606->0.7045 (-0.1561) | **1.4401** | **78.0%** (CD:79.5%) | 12.0% | 2.21/2.31 | R2:1214 / R3:1047 tok/s (1276 KB, 14.5ms) |
| **BReC-DM6L-9M (Fast 6L Untied DualMem)** | 9.17M | 1.59 GB | 97,530 | **0.8353** | 0.8546->0.7053 (-0.1493) | **1.4233** | **80.0%** | 22.5% | 2.60/2.72 | 1062 tok/s (1203 KB, 9.8ms) |
| **FairHybrid-8L-11M (No FG2)** | 11.24M | 1.79 GB | 85,438 | **0.8247** | 0.8475->0.6961 (-0.1514) | **1.4109** | **70.0%** | 13.0% | 3.46/3.71 | 916 tok/s (1260 KB, 10.2ms) |
| **FairHybrid-8L-11M + FG2 (8L Untied DualMem)** | 11.44M | 2.06 GB | 80,773 | **0.8212** | 0.8411->0.6898 (-0.1513) | **1.4084** | **78.0%** | 16.5% | 2.58/2.92 | 916 tok/s (1276 KB, 11.9ms) |
