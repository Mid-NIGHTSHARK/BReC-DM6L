# Milestone 46 — Causal Random-Offset Abacus on `BReC-DM6L-9M` @ 251.66 MB (Calibrated `eval_v2`)
*Generated: 2026-12-01 16:53:28 (Mac Studio M4 Max — AMP v2 + eval_v2)*

| Model @ 251.66 MB | Params | RAM | Train B/s | Code 2K | Code 8K (512KB) | Edu 2K | Algo ID Clean | Algo OOD Total | OOD Add (6-8d) | OOD Mod | OOD VTrace | Decode 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-9M (v0.15.0 Baseline)** | 9.17M | 1.59 GB | 97,530 | **0.8353** | 0.7053 | **1.4233** | **80.0%** | **22.5%** | **0.0%** | 30.4% | 33.8% | 1062 tok/s |
| **BReC-DM6L-Abacus-9M (6L DualMem + Causal Abacus)** | 9.18M | 1.82 GB | 95,743 | **0.8369** | 0.7081 | **1.4241** | **80.5%** | **14.0%** | **0.0%** | 17.4% | 22.5% | 1048 tok/s |
| **BReC-DM6L-WideFFN-11M (6L, d_ffn=1408)** | 10.94M | 1.67 GB | 90,804 | **0.8243** | 0.6927 | **1.4119** | **75.5%** | **15.5%** | **0.0%** | 13.0% | 31.0% | 1063 tok/s |
