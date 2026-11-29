# Milestone 28 — BReC-v13 4-Way Isolated 50.33 MB Ablation Lab Report
*Generated: 2026-11-27 21:16:08 (Mac Studio M4 Max — Exact Single-Variable Isolation vs BReC-v12.1)*

| Variant @ 50.33 MB | Params | Time | Speed B/s | FP32 RAM | Code 2K | Code R2 | Code 8K | Edu 2K | Algo ID | PK 1K/8K BPB | R4-R3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anchor: BReC-v12.1 (M26B)** | 6.83M | 8.1m | 103,786 | 3.45 GB | **1.1083** | — | **0.9099** | **1.6728** | 6.5% | 3.69 / 4.00 | +0.0297 |
| **Lab A: Progressive R=1->2->3 + 1/R** | 6.83M | 6.2m | 134,798 | 3.44 GB | **1.1109** | 1.1248 | **0.9201** | **1.6697** | 5.0% | 3.35 / 3.82 | +0.0253 |
| **Lab B: Canon-k4 + Value Residual** | 6.84M | 8.9m | 94,226 | 3.73 GB | **1.1074** | 1.1371 | **0.9134** | **1.6728** | 15.5% | 3.28 / 3.63 | +0.0290 |
| **Lab C: NorMuon Optimizer** | 6.83M | 7.9m | 106,302 | 3.44 GB | **1.1039** | 1.1304 | **0.9000** | **1.6704** | 6.5% | 3.48 / 3.76 | +0.0245 |
| **Lab D: mHC (n=2 Dual-Stream Core)** | 6.83M | 9.5m | 88,203 | 3.91 GB | **1.1128** | 1.1572 | **0.9188** | **1.6729** | 6.5% | 3.85 / 4.37 | +0.0440 |
