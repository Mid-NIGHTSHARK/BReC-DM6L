# Milestone 59 — Flagship 18M-v2 Scale-Up Showdown @ 503.32 MB (Calibrated `eval_v2`)
*Generated: 2026-12-05 15:26:53 (Mac Studio M4 Max — Identical mix_500mb + mc8k_v3 + AMP v2 + Zero-Leak 500M Algo)*

| 503.32 MB Model | Params | RAM | Train B/s | SSMax | KV @ 8 KB | Code 2K Full | Code 8K (512KB) | Edu 2K Full | 500M Algo ID | Algo OOD | PK48 1K/8K BPB | Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Standard-18M (8L Dense RoPE+SwiGLU Control)** | 18.62M | 2.69 GB | 121,447 | — | 14456 KB | **0.7557** | **1.4607** | **1.3360** | **75.5%** | **18.5%** (vt:30%) | 2.41/4.90 | 686 tok/s (9.3ms) |
| **BReC-DM6L-18M (v1 Flagship, M47A)** | 18.65M | 2.12 GB | 64,602 | 0.269 | 2380 KB | **0.7305** | **0.6172** | **1.3220** | **83.5%** | **20.0%** (vt:35%) | 2.19/2.30 | 1051 tok/s (14.1ms) |
| **BReC-DM6L-v2-18M (M59: GDN2-Neg + after_global2 Engram)** | 25.39M | 2.58 GB | 74,698 | 0.240 | 2383 KB | **0.7241** | **0.6138** | **1.3120** | **84.5%** | **43.0%** (vt:100%) | 2.45/2.77 | 858 tok/s (14.5ms) |
