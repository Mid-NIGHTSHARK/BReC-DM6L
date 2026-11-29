# Next Research Agenda: Fixing Bugs & Designing `BReC-v14` (Pre-50M Scale-Up)

Before next weekend's `50M` (`1.5–2.0 GB`) scale-up, we execute a two-part sprint to make our architecture genuinely stronger, faster, and bug-free.

## Track 1: Immediate Engineering Fixes (Zero Architectural Risk)

1. **Fix MLX 0-Dim Scalar AMP Bug:** Change `char_alpha` and `step_scale` from `mx.array(1.0)` (0-dim) to `mx.ones((1,), dtype=mx.float32)` (1-D) + add a mandatory unit test verifying exact FP32->BF16 scalar preservation inside `mx.compile`. Expected immediate gain on `18M`: unlock full `CharHead-8k` & loop step scaling (~`-0.02 to -0.03 BPB` on `Code 2K`).
2. **Crash-Proof Resumable AMP Trainer:** Save `model + master_params + opt.state + step + loader_seed` every N steps with `--resume` support (essential for `12–18 hr` `50M` runs).
3. **`CharHead-16k` Upgrade for `50M`:** Scale `mc8k_v3` -> `mc16k` (keeping digit-atomic tokenization) to cut sequence length ~15% and speed up `50M` attention/prefill.
4. **WSD Schedule + Clean CoT Annealing + SFT v3:** Reserve final 15% decay for clean Python + natural-language CoT math/tracing + long-context retrieval to eliminate chat format brittleness (`245+318=560`) and evaluate on strictly unseen held-out prompts.

## Track 2: Deep Architecture Research Queue (Designing `BReC-v14` to Cross `BASELINE.md`)

Target our three remaining gaps: **(A) Algorithmic State Tracking & OOD Carry Math**, **(B) True Sub-Quadratic / Bounded Long-Context Memory past `64 KB`**, and **(C) Active Compute Efficiency (currently D+)**.

Papers to analyze and distill into clean `50.33 MB` isolated lab tests:
1. **Recurrent Looped Transformer (RLT, arXiv:2610.07591, Oct 2026):** Splits parallel causal encoder + single global KV bank from a decoder with **per-token recurrent feedback** across time — achieves ~100% length generalization on 256-bit parity, 97% on 256-op S5 permutations, and 93% on modular arithmetic where Transformers fail. *Hypothesis for `BReC-v14`:* Our `BReC-v13` already has the exact encoder/single-global-KV/SWA-decoder skeleton; testing lightweight **cross-token recurrent state feedback** (or chunk-free recurrent carry) could unlock OOD 6–8 digit arithmetic and `95%+` `mod_chain`/`var_trace`.
2. **Kwai Summary Attention V2 / C-KSA (arXiv:2610.18654, Oct 2026) & GLIDE Guided Layerwise Hybrid Attention (arXiv:2607.24788, 2026):** Combines contiguous local/selected attention with a compressed Summary ring buffer (`40–74%` smaller cache + `2.16x` prefill speedup at `128K`) or depth-aware linear+SWA hybrid gating (`45–62x` KV I/O cut). *Hypothesis for `BReC-v14`:* Replace/augment our `O(L)` `Global-NoPE` bank with a **Summary-Compressed Global Bank** so KV memory stays tiny and prefill stays fast even at `32K–128K`, without losing `V11c`'s exact copy accuracy.
3. **How Linear Attention Remembers (arXiv:2609.33093, Sep 2026) & DeepLoop / ARLoop / Rotate the Loop (2026):** Mechanistic analysis of write-retain-read dynamics in delta-rule states, attention residuals across loops, and blockwise conformality / overthinking prevention (`R=4` test-time scaling without drift).
4. **Compute Reduction Without Collapse:** Test **Progressive Windowing (`SWA-32 -> SWA-64 -> SWA-128`)** or **Loop-1 Attention-Skip** on dense Metal kernels to lift our `D+` training compute grade cleanly.
