# BReC — Byte-Aware Recurrent Compact Language Models (Apple Silicon MLX)

An independent, from-scratch LLM architecture research project built on a single Mac Studio (M4 Max, Apple MLX) exploring how to get **more intelligence, longer context, and stronger reasoning from dramatically fewer parameters, less memory, and less data**.

> **For AI Agents / Collaborators:** Start with [`AGENTS.md`](AGENTS.md) for the exact architecture rules, MLX gotchas, and dead-end registry, and [`BASELINE.md`](BASELINE.md) for the live benchmark numbers to beat.

## Headline Results (`BReC-v13` vs. Symmetric Muon Dense Transformers)

All `251.66 MB` models below share the exact same corpus, byte-normalized BPB metric, `Soft-MTP`, and Muon/NorMuon optimization (zero confounders):

| Model | Data | Params | Train RAM | KV @ 8 KB | Code 2K | Code 8K | Edu 2K | Algo ID | Passkey 1K/8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0-Muon-7M` *(1:1 Iso-Param Dense)* | 252 MB | 6.89M | 4.02 GB | 6,384 KB | 0.9165 | 1.6463 | 1.4864 | 58.0% | 3.83 / 5.48 |
| **`BReC-v13-7M`** *(FP32)* | 252 MB | **6.84M** | 3.73 GB | **1,260 KB** | **0.8634** | **0.6571** | 1.4510 | 60.0% | **2.51 / 2.02** |
| `B0-Muon-mc8k` *(2.3x Larger Dense)* | 252 MB | 15.88M | 4.40 GB | 6,392 KB | 0.8503 | 1.7234 | 1.4164 | 77.5% | 3.55 / 6.97 |
| `B0-Muon-16k` *(2.8x Larger Dense)* | 252 MB | 19.03M | 4.23 GB | 5,768 KB | 0.8715 | 1.4816 | 1.4252 | 39.0% | 2.84 / 8.15 |
| **`BReC-v13-18M`** *(FP32-Master AMP)* | 503 MB | **18.78M** | **1.92 GB** | 3,120 KB | **0.7731** | **0.5654** | **1.3483** | **84.5%** | **2.96 / 2.87** |

### Key Takeaways
- **1:1 Iso-Parameter Sweep:** `6.84M BReC-v13` beats `6.89M B0-Muon` by `-0.053 BPB` at `2 KB`, `-0.989 BPB` at `8 KB`, uses **5.1x less KV-cache**, and rivals `2.8x` larger `19M B0-Muon` at `2 KB`.
- **4x Context Extrapolation Without Collapse:** Trained strictly at `2 KB`, `BReC-v13-18M` improves monotonically to **`0.5654 BPB` at `8 KB` Python** and sharpens zero-shot Passkey retrieval (`2.96 -> 2.87 BPB`), whereas RoPE dense Transformers explode (`1.48–1.72 BPB`).
- **Low-Memory Flagship Training & Fast Local Decode:** True FP32-Master + BF16-Compute AMP trains `18.78M` params in **`1.92 GB` peak RAM**; compiled `StaticV13Engine` decodes at **`1,242 tok/s` (`Fused R=2`) / `1,027 tok/s` (`R=3`)** at `8 KB`.

## Quick Start

```bash
# 1. Setup virtual environment (Apple Silicon macOS)
python3.12 -m venv .venv
.venv/bin/pip install -e .

# 2. Verify BReC-v13 causality, gradient parity, AMP, and compiled decode engine
.venv/bin/pytest -v tests/test_m28b_v13.py tests/test_m29a_v13_250m.py tests/test_m29b_v13_18m.py

# 3. Reproduce 50.33 MB fast lab run (~7.4 min on M4 Max)
.venv/bin/python scripts/run_m28b_v13.py --data-dir data/mix_250mb --train-mb 50.33
```

## Documentation

- [`AGENTS.md`](AGENTS.md) — AI agent / researcher handoff guide, MLX rules, and dead-ends
- [`BASELINE.md`](BASELINE.md) — Rolling benchmark baseline & promotion protocol
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Full mathematical specification of BReC-v13
- [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) — Chronological record of Milestones 1–29B
- [`docs/NEXT_RESEARCH_AGENDA.md`](docs/NEXT_RESEARCH_AGENDA.md) — Immediate bug fixes & late-2026 research roadmap toward BReC-v14 & 50M
