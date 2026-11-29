# BReC — Byte-Aware Recurrent Compact Language Models (Apple Silicon MLX)

An independent, from-scratch LLM architecture research project built on a single Mac Studio (M4 Max, Apple MLX) exploring how to get **more intelligence, longer context, and stronger reasoning from dramatically fewer parameters, less memory, and less data**.

> **For AI Agents / Collaborators:** Start with [`AGENTS.md`](AGENTS.md) for the exact architecture rules, MLX gotchas, and dead-end registry, and [`BASELINE.md`](BASELINE.md) for the live `v0.14.0` benchmark numbers to beat.

## Headline Results (`BReC-v14` vs. Symmetric Muon Dense Transformers)

All `251.66 MB` models below share the exact same corpus, byte-normalized BPB metric, `Soft-MTP`, and Muon/NorMuon optimization (zero confounders):

| Model | Data | Params | Train RAM | KV @ 8 KB | Code 2K | Code 8K | Edu 2K | Algo ID | Passkey 1K/8K BPB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0-Muon-7M` *(1:1 Iso-Param Dense)* | 252 MB | 6.89M | 4.02 GB | 6,384 KB | 0.9165 | 1.6463 | 1.4864 | 58.0% | 3.83 / 5.48 |
| `BReC-v13-7M` *(Previous Champion, FP32)* | 252 MB | 6.84M | 3.73 GB | 1,260 KB | 0.8634 | 0.6571 | 1.4510 | 60.0% | 2.51 / 2.02 |
| **`BReC-v14-7M`** *(Dual-Memory AMP)* | 252 MB | **7.04M** | **2.20 GB** | **1,276 KB** | **0.8532** | **0.6507** | **1.4423** | **79.0%** | **2.35 / 2.48** |
| `B0-Muon-mc8k` *(2.26x Larger Dense)* | 252 MB | 15.88M | 4.40 GB | 6,392 KB | 0.8503 | 1.7234 | 1.4164 | 77.5% | 3.55 / 6.97 |
| `B0-Muon-16k` *(2.70x Larger Dense)* | 252 MB | 19.03M | 4.23 GB | 5,768 KB | 0.8715 | 1.4816 | 1.4252 | 39.0% | 2.84 / 8.15 |
| **`BReC-v13-18M`** *(503 MB Flagship Ref)* | 503 MB | **18.78M** | **1.92 GB** | 3,120 KB | **0.7731** | **0.5654** | **1.3483** | **84.5%** | **2.96 / 2.87** |

### Key Takeaways (`v0.14.0-baseline`)
- **7M Matches & Out-Reasons 2.26x Larger Dense Transformer:** `7.04M BReC-v14` beats `15.88M B0-Muon-mc8k` on `Algo ID` (`79.0%` vs `77.5%`), matches it within `+0.0029 BPB` at `2 KB` (`0.8532` vs `0.8503`), crushes it by **`-1.073 BPB`** at `8 KB` (`0.6507` vs `1.7234`), and uses **5.0x less KV-cache** and **2.0x less training RAM**.
- **Dual-Memory Complementarity (`FG2-GDN+` + `Global-NoPE`):** Combining a persistent `16 KB` associative cross-token state matrix (`FG2-GDN+`, chunkwise-WY prefill / $O(1)$ recurrent decode) with a single `Depth-2 Global-NoPE` (`SSMax-Sink`) bank achieves flat zero-shot needle retrieval (`2.35 -> 2.48 BPB` from `1K -> 8K`) without exact-copy loss.
- **Fast Local Decode & Crash-Proof Resumable AMP:** Compiled `StaticBReCV14Engine` decodes at **`1,215 tok/s` (`Fused R=2`, `0.8624` BPB — beating `v13` at `R=3`)** and **`1,041 tok/s` (`R=3`)** at `8 KB` with `< 1.3e-6` cross-chunk numerical parity and `0.00000` live-vs-reload checkpoint parity.

## Quick Start

```bash
# 1. Setup virtual environment (Apple Silicon macOS)
python3.12 -m venv .venv
.venv/bin/pip install -e .

# 2. Verify BReC-v14 causality, gradient parity, resumable AMP, and compiled decode engine
.venv/bin/pytest -v tests/test_m30a_v13_1_amp.py tests/test_m32_v14.py

# 3. Reproduce 251.66 MB BReC-v14-7M run (~47 min on M4 Max, supports --resume)
.venv/bin/python scripts/run_m32_v14_250m.py --data-dir data/mix_250mb --out-dir runs/m25_overnight
```

## Documentation

- [`AGENTS.md`](AGENTS.md) — AI agent / researcher handoff guide, MLX rules, and dead-ends
- [`BASELINE.md`](BASELINE.md) — Rolling v0.14.0 benchmark baseline & promotion protocol
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Full mathematical specification of BReC-v14
- [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md) — Chronological record of Milestones 1–32
- [`docs/NEXT_RESEARCH_AGENDA.md`](docs/NEXT_RESEARCH_AGENDA.md) — Active research roadmap toward BReC-v15 & 50M
