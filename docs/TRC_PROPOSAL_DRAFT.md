# Google TPU Research Cloud (TRC) Proposal Draft — BReC-DM6L Scaling

## Project Title
**Scaling Byte-Recurrent Dual-Memory Hybrid Transformers (`BReC-DM6L`) from 50M to 300M+ Parameters on Cloud TPUs**

## Principal Investigator / Repository
- **Project:** `BReC-DM6L` (`v0.16.0-50m-flagship`, Apache-2.0)
- **Local Baseline Hardware:** Apple M4 Max (unified memory, MLX)

## 1. Scientific Motivation
Standard dense Transformers suffer from quadratic KV-cache growth and struggle with zero-shot length extrapolation beyond their pretraining window. Pure linear-attention/state-space models scale linearly in memory but often underperform on exact needle-in-a-haystack retrieval at long contexts.

`BReC-DM6L` resolves this trade-off with a 6-layer Dual-Memory Hybrid architecture:
1. **Recurrent + Local Layers (0–3):** Decoupled 8-head Gated DeltaNet (`FG2-GDN+`) paired with `Canon-k4` causal convolutions, `ReLU²` MLPs, and 128-token Sliding Window Attention (`SWA-128`).
2. **Global NoPE SSMax-Sink Layers (4–5):** Full-context NoPE attention with learnable sink tokens and logarithmic `SSMax` scaling.
3. **Byte-Aware `CharHead-16k`:** `MorphChar-16384` (`mc16k_v1`) embeddings with a bounded byte-level residual (`char_alpha = 2 * sigmoid(char_alpha_logit)`).

## 2. Prior Results (Verified Locally on M4 Max)
- **18M Flagship (`v0.15.0-18m-flagship`, 503 MB):** Beat a 1:1 dense Llama-style control (`B0-Standard-18M`) on `val_bpb` and achieved `100%` vs `0%` on 8 KB retrieval.
- **50.61M Flagship (`v0.16.0-50m-flagship`, 1,500 MB):** Reached `val_bpb = 1.0033` (`val_ppl = 12.69`) and `100.0%` zero-shot retrieval from `1K` up to `32K` tokens.
- **Portable PyTorch Export:** Exact MLX-to-PyTorch parity (`max_abs_diff < 2e-3`) ready for JAX/Flax or PyTorch/XLA TPU execution.

## 3. TPU Compute Request & Scaling Plan
- **Requested Hardware:** `v4-8` (or `v5litepod-8`) Cloud TPU slice for 30 days.
- **Milestones:**
  1. Port `export/brec_dm6l_torch.py` to `torch_xla` / JAX and validate 50M throughput.
  2. Train `BReC-DM6L-150M` and `BReC-DM6L-300M` on 10B–30B tokens of FineWeb-Edu + StarCoder + SlimPajama.
  3. Evaluate full-split `LAMBADA`, `HellaSwag`, `PIQA`, `RULER` (up to `128K`), and release open Apache-2.0 weights.
