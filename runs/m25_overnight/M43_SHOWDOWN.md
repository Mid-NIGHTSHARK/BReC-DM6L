# Milestone 43 — Attribution & Step-Specialized FFN 251.66 MB Showdown (Calibrated `eval_v2`)
*Generated: 2026-11-30 22:24:25 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Fair-Hybrid-7M (Iso-Param Control)** | 6.90M | 1.53 GB | 111,204 | **0.8689** | 0.8870->0.7321 (-0.1549) | **1.4573** | **75.5%** | 17.0% | 2.92/3.02 | 956 tok/s (1248 KB, 7.7ms) |
| **BReC-v14-Clean-7M (v0.14.1 Baseline)** | 7.04M | 2.17 GB | 88,453 | **0.8475** | 0.8606->0.7045 (-0.1561) | **1.4401** | **78.0%** (CD:79.5%) | 12.0% | 2.21/2.31 | R2:1214 / R3:1047 tok/s (1276 KB, 14.5ms) |
| **BReC-v14-StepFFN-7.6M (Rank-128 Step FFN + Ckpt FG2)** | 7.64M | 2.23 GB | 84,172 | **0.8398** | 0.8502->0.6948 (-0.1554) | **1.4326** | **70.5%** (CD:69.5%) | 17.5% | 2.20/2.32 | R2:1158 / R3:961 tok/s (1276 KB, 12.6ms) |
| **B0-Fair-Hybrid-11M (Exact Untied Twin)** | 11.24M | 1.79 GB | 85,438 | **0.8247** | 0.8475->0.6961 (-0.1514) | **1.4109** | **70.0%** | 13.0% | 3.46/3.71 | 916 tok/s (1260 KB, 10.2ms) |
| **B0-Fair-Hybrid-11M + FG2-GDN+ (Attribution)** | 11.44M | 2.06 GB | 80,773 | **0.8212** | 0.8411->0.6898 (-0.1513) | **1.4084** | **78.0%** | 16.5% | 2.58/2.92 | 916 tok/s (1276 KB, 11.9ms) |
