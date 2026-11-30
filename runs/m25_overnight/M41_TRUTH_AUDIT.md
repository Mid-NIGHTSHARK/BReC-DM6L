# Milestone 41 — Calibrated `eval_v2` Ground-Truth Audit (Saved 251.66 MB Checkpoints)
*Generated: 2026-11-30 16:26:41 (Mac Studio M4 Max — Zero Slice Bias, Zero Algo Leak, Compiled Static Decode)*

## 1. Legacy `eval_algo_id.json` Train-Leakage Audit
- Unique synthetic algorithmic lines in `train.bin`: **1,054,187**
- Verbatim leaks in legacy `eval_algo_id.json`: **44/200 (22.0%)**
- Per-task verbatim leak: `{'mod_chain': {'leaked': 35, 'total': 55, 'leaked_pct': 63.6}, 'multi_digit_add': {'leaked': 9, 'total': 69, 'leaked_pct': 13.0}, 'var_trace': {'leaked': 0, 'total': 76, 'leaked_pct': 0.0}}`
- Verified `eval_algo_id_clean.json` leaks: **0/200 (0.0%)**

## 2. Calibrated 251.66 MB Leaderboard (Matched 512 KB Long Context + 48-Trial Passkey + Zero-Leak Algo)

| Model @ 251.66 MB | Code 2K Full | Code 2K->8K (Same 512 KB) | Edu 2K->8K (Same 512 KB) | Algo ID Clean (0-Leak) | Algo OOD | PK 1K/8K Greedy EM | PK 1K/8K Digit BPB | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Muon-7M (6.89M Dense)** | **0.9165** | 0.9419 -> **1.6845** (+0.7426) | 1.4706 -> 1.8489 (+0.3783) | **59.0%** | 12.5% | 0.0% / 0.0% | 3.81 / 5.61 | 998 tok/s (6703 B/s, 7228 KB) |
| **B0-Muon-mc8k (15.88M Dense)** | **0.8503** | 0.8763 -> **1.7895** (+0.9132) | 1.4001 -> 1.8802 (+0.4801) | **76.5%** | 16.5% | 0.0% / 0.0% | 3.56 / 6.84 | 918 tok/s (5654 B/s, 7228 KB) |
| **BReC-v14-7M (7.04M Baseline)** | **0.8532** | 0.8663 -> **0.7111** (-0.1552) | 1.4261 -> 1.4121 (-0.0140) | **76.5%** | 16.0% | 0.0% / 0.0% | 2.40 / 2.33 | R2:1233 / R3:1058 tok/s (5396 B/s, 1276 KB) |
| **BReC-v15-7M (7.09M M40)** | **0.8496** | 0.8701 -> **0.7189** (-0.1512) | 1.4248 -> 1.4067 (-0.0181) | **77.5%** | 16.0% | 0.0% / 0.0% | 2.73 / 4.30 | R2:1246 / R3:1097 tok/s (5598 B/s, 1276 KB) |

## 3. Real Non-Bypassing LoopCD Audit on `BReC-v14-7M` (Zero-Leak Algo ID & OOD)

| LoopCD Mode | Clean ID EM | mod_chain | add | var_trace | OOD EM | OOD var_trace |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R2_base` | **68.5%** | 40.3% | 98.5% | 66.7% | 14.0% | 21.1% |
| `R2_hidden_0.25` | **68.5%** | 40.3% | 98.5% | 66.7% | 12.5% | 19.7% |
| `R3_base` | **76.5%** | 40.3% | 98.5% | 90.9% | 16.0% | 32.4% |
| `R3_hidden_0.25` | **78.0%** | 41.8% | 98.5% | 93.9% | 16.5% | 31.0% |
| `R3_logits_0.50` | **79.0%** | 44.8% | 98.5% | 93.9% | 17.5% | 31.0% |
