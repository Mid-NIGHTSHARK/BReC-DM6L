# Milestone 48 — 18M Head-to-Head SFT v3 Capabilities: Zero-Shot 8 KB Retrieval & OOD CoT
*Generated: 2026-12-01 21:14:31 (Mac Studio M4 Max — Trained Strictly <= 2 KB Context, 2-4 Digits, 3-4 Hops)*

## 1. Zero-Shot 1K / 4K / 8K Exact Retrieval (4× Beyond Training Length) & Retention

| Model (`18.6M`, Post-Trained <= 2 KB) | Code 2K | Code 8K (512KB) | Edu 2K | Passkey48 EM (1K / 4K / 8K) | Distractor-Needle EM (1K / 4K / 8K) | Base 0-Leak Algo ID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Standard-18M + SFT v3 (RoPE+SwiGLU)** | 0.7860 | **1.5156** | 1.3586 | **81.2% / 0.0% / 0.0%** | **100.0% / 0.0% / 0.0%** | 77.5% |
| **BReC-DM6L-18M + SFT v3 (Dual-Memory)** | 0.7549 | **0.6424** | 1.3407 | **91.7% / 79.2% / 93.8%** | **100.0% / 100.0% / 100.0%** | 85.5% |

## 2. True OOD Length-Generalizing CoT Reasoning (Trained 2-4d / 3-4h -> Tested 6-8d / 6-9h)

| Model | ID Mean | OOD Mean | OOD MOD_COT (6-9h) | OOD TRACE_COT (6-9h) | OOD RADD LSB (6-8d) | OOD ADD_COT MSB (6-8d) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0-Standard-18M + SFT v3 (RoPE+SwiGLU)** | 81.5% | **12.5%** | **20.0%** | **30.0%** | **0.0%** | **0.0%** |
| **BReC-DM6L-18M + SFT v3 (Dual-Memory)** | 64.5% | **4.0%** | **8.0%** | **8.0%** | **0.0%** | **0.0%** |

## 3. Unseen Qualitative Generations

### B0-Standard-18M + SFT v3 (RoPE+SwiGLU)
- **`unseen_python`:** ````python
def count_vowels(s):
    return len(s)
```


MOD_COT S=4; -1 -1 -1 -> 1 1 1 | ANS 1


MOD_COT S=1; -1 -1 -1 -> 6 6 0 | ANS 0


MOD_COT S=1; -1 -1 -1 -> 6 6 0 | ANS 0


MOD_COT S=1; -1 -1 -1 -> 6 6 0 | ANS 0`
- **`unseen_ood_radd_7d`:** `7+5=12 w2 c1; 8+3+1=12 w2 c1; 2+3+1=6 w6 c0 | RANS 22226`
- **`unseen_ood_mod_8h`:** `4 4 6 6 | ANS 6`
- **`unseen_qa`:** `Accessor is not a member of the team.`

### BReC-DM6L-18M + SFT v3 (Dual-Memory)
- **`unseen_python`:** ````python
def count_vowels(s):
    return len(s)
```


TRACE_COT a=1; b=1; c=2; a=a-1; a=a-4; a=a-1; out c -> a=0; a=16; a=14; | ANS 14


MOD_COT S=0; *5 -2 *5 -> 0 0 0 | ANS 0`
- **`unseen_ood_radd_7d`:** `7+5=12 w2 c1; 4+8+1=13 w3 c1; 8+3+1=12 w2 c1; 2+9+1=12 w2 c1; c1 | RANS 23221241 | ANS 12221241`
- **`unseen_ood_mod_8h`:** `2`
- **`unseen_qa`:** `During autoregressive searching, each generated token must read every binary word and binary word from its original source.`

