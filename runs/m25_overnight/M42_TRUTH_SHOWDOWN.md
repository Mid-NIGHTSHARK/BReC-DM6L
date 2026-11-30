# Milestone 42 — The Truth-Serum 251.66 MB Fair Dense Hybrid Showdown (Calibrated `eval_v2`)
*Generated: 2026-11-30 18:56:17 (Mac Studio M4 Max — Identical AMP v2 + NorMuon + 3-Way wd=0.0 + Shuffled Epoch Packing)*

| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K Full | Code 2K->8K (512KB) | Edu 2K Full | Algo ID Clean | Algo OOD | PK48 1K/8K EM (BPB) | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Muon-7M (Legacy FP32 RoPE)** | 6.89M | 4.02 GB | 218,260 | **0.9165** | 0.9419->1.6845 (+0.7426) | **1.4864** | **59.0%** | 12.5% | 0%/0% (3.81/5.61) | 998 tok/s (7228 KB, 4.7ms) |
| **B0-Muon-mc8k (Legacy FP32 RoPE)** | 15.88M | 4.40 GB | 122,618 | **0.8503** | 0.8763->1.7895 (+0.9132) | **1.4164** | **76.5%** | 16.5% | 0%/0% (3.56/6.84) | 918 tok/s (7228 KB, 7.7ms) |
| **BReC-v14-7M (v0.14.0 Old Trainer)** | 7.04M | 2.20 GB | 89,550 | **0.8532** | 0.8663->0.7111 (-0.1552) | **1.4423** | **76.5%** | 16.0% | 0%/0% (2.40/2.33) | R2:1233 / R3:1058 tok/s (1276 KB, 12.7ms) |
| **BReC-v14-Clean-7M (Trainer v2: wd=0+Epoch)** | 7.04M | 2.17 GB | 88,453 | **0.8475** | 0.8606->0.7045 (-0.1561) | **1.4401** | **78.0%** | 12.0% | 0%/0% (2.21/2.31) | R2:1214 / R3:1047 tok/s (1276 KB, 14.5ms) |
| **B0-Fair-Hybrid-7M (Iso-Param Non-Looped)** | 6.90M | 1.53 GB | 111,204 | **0.8689** | 0.8870->0.7321 (-0.1549) | **1.4573** | **75.5%** | 17.0% | 0%/0% (2.92/3.02) | 956 tok/s (1248 KB, 7.7ms) |
| **B0-Fair-Hybrid-11M (Exact Untied Iso-FLOP)** | 11.24M | 1.79 GB | 85,438 | **0.8247** | 0.8475->0.6961 (-0.1514) | **1.4109** | **70.0%** | 13.0% | 0%/0% (3.46/3.71) | 916 tok/s (1260 KB, 10.2ms) |
