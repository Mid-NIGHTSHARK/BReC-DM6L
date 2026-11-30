# Milestone 39 (Track A — BReC-v15 Round 7) — Final 2-Way Surgical Polish Lab @ 50.33 MB (AMP)
*Generated: 2026-11-30 14:29:17 (Mac Studio M4 Max — Single-Variable Polish vs M37-B & M38-B)*

| Variant @ 50.33 MB (AMP, 10/10/80) | Params | Time | Speed B/s | RAM | Code 2K | Code R2 | Code 8K | Edu 2K | Algo ID / OOD | PK 1K/8K | R4-R3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline v0.14.0: PARCAE+FG2 (M30B)** | 7.04M | 9.5m | 87,809 | 2.19 GB | **1.0795** | 1.0855 | **0.8803** | **1.6455** | 15.0% / 7.5% | **2.61 / 2.75** | +0.0214 |
| **M37-B Anchor: Zero-6D KDA + Scalar β_v (4H)** | 7.09M | 9.4m | 88,506 | 2.19 GB | **1.0708** | 1.0752 | **0.8667** | **1.6413** | 16.5% / 7.0% | 4.18 / 4.60 | +0.0232 |
| **M38-B Ref: Ungated ARLoop Coda (40% z3 init)** | 7.09M | 9.9m | 84,830 | 2.30 GB | 1.0802 | 1.0822 | 0.8900 | 1.6455 | **20.5%** / 8.5% | 3.45 / 4.13 | +0.0153 |
| **Lab 39-A: M37-B + Gated Per-Channel ARLoop Coda (α0=0.047)** | 7.09M | 9.9m | 84,813 | 2.32 GB | **1.0731** | 1.0766 | **0.8736** | **1.6410** | 17.5% / 7.5% | 3.38 / 4.01 | +0.0200 |
| **Lab 39-B: M37-B + 6-Head Prelude KDA (192-dim / 24 KB State)** | 7.22M | 10.0m | 83,658 | 2.24 GB | **1.0732** | 1.0783 | **0.8718** | **1.6423** | 14.0% / 8.0% | 3.36 / 4.07 | +0.0236 |
