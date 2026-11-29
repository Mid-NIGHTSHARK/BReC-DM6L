# AGENTS.md — AI Researcher & Coding Agent Handoff Guide

Read this file first before modifying code or proposing experiments.

## 1. Research Mission
Build a genuinely novel, open-source LLM architecture from scratch on Apple Silicon (MLX) that achieves:
1. **Far fewer parameters** (~2.3x–2.8x smaller than dense Transformers at matched quality)
2. **Higher data efficiency** (extract more structure & reasoning per megabyte)
3. **Far less memory** (both training RAM via FP32-Master AMP and live inference KV-cache via SWA rings + single Global-NoPE bank)
4. **Lower active compute** (still our #1 open research frontier — currently graded D+ on training speed)
5. **True generalization** (long-context extrapolation, algorithmic state tracking, zero-shot retrieval, and non-brittle chat transfer)

## 2. Current Champion Architecture (`BReC-v13`)
- **Production Model:** `brec/morphloop_v13.py` (`MorphLoopV13Model`, `StaticV13Engine`) & `brec/morphloop_v13_anytime.py`
- **Optimizer:** `brec/normuon.py` (`NorMuon` for 2D hidden weights + `AdamW` for embeddings/norms/biases/scalars/Canon)
- **Active Benchmarks:** See `BASELINE.md` for exact numbers and promotion gates.
- **Core Stack:**
  1. `16`-byte full-rank factorized `CharHead-8k` (`mc8k_v3` digit-atomic tokenizer; folds into `E_eff` at 0 decode cost)
  2. `Prelude` (SWA-128 RoPE + `Canon-k4`, emits `V0`) -> `RecurrentCore` (`R=3` weight-tied `PARCAE` contractive mixing with `1/R` residual scaling) -> `Coda` (SWA-128 RoPE + `Canon-k4` + `V0`)
  3. **Depth-2 `Global-NoPE` + Hoisted `SSMax` + 1 Learned Attention Sink** (single global KV bank projected after `Prelude + Loop-0 Local`)
  4. **`Canon-k4`** residual depthwise causal convs + **Cross-Layer `V0` Value Residual**
  5. **Single-pass `Soft-MTP` (`K=1`)** + **Progressive Loop Curriculum (`10/10/80` R=1->2->3)** + **Gentle 1-Seq Anytime CE (`0.04/0.08`, zero `halt_head`)**

## 3. Hard-Won MLX & Engineering Rules (NEVER VIOLATE)
1. **NEVER use 0-dim scalar `mx.array(1.0)` parameters with `mx.compile` + `bfloat16`:** In Apple MLX Metal, casting a 0-dim scalar `float32 -> bfloat16` inside `mx.compile` mis-emits FP16 bits into the BF16 register (`1.303` became `0.0444` during M29B!). **ALWAYS use 1-D shape `(1,)` arrays (`mx.ones((1,), dtype=mx.float32)`) for scalar learnable parameters (`char_alpha`, `step_scale`, etc.).**
2. **Metal SDPA GQA Constraint:** `n_heads % n_kv_heads == 0` is strictly enforced by `mx.fast.scaled_dot_product_attention`. Keep `d_head = 64` whenever possible for optimal Metal FlashAttention tiling.
3. **Zero Embedding/Canon/Sink Leak into Muon/NorMuon:** `tok_emb`, `id_emb`, `char_emb`, `canon_*.w`, `sink_k/v`, `ssmax_s`, and 1D params MUST go to `AdamW`. Routing embeddings into Newton-Schulz destroys convergence (proven in M25 -> M25B).
4. **Never Train in Pure BF16 Weights:** `model.set_dtype(mx.bfloat16)` without FP32 master weights causes Muon rounding stalls at low LR (proven in M25 Job 5). Always use **True FP32-Master + BF16-Compute AMP** (cut 18M RAM from `4.36 GB -> 1.92 GB`).
5. **Single-Variable Ablations Only:** Always isolate new ideas at `50.33 MB` (`~6–8 min` on M4 Max) against `BASELINE.md` before fusing. Never bundle 3+ untested ideas in one run (lesson from M26).
6. **Mandatory Pre-Flight Tests Before Every Training Run:** Every new architecture MUST pass pytest checks for: (a) parameter budget, (b) `0.00e+00` strict causality, (c) `< 1e-4` `mx.checkpoint` gradient parity, (d) `< 1e-5` incremental KV-cache decode parity past `swa_window`, and (e) 8-step compiled convergence on real `mc8k_v3`.
7. **Immutable Core Files:** Do not silently rewrite historical files in `brec/` when testing a new variant—subclass or create a new versioned module until the new variant beats `BASELINE.md` and is formally promoted.

## 4. Confirmed Dead-Ends (Do NOT Re-Propose Without a Fundamentally New Mechanism)
- **Sparse MoE on M4 Max (`M18`):** Collapsed/underperformed dense recurrence and slowed single-token Metal decode by 30%.
- **Token-Level Adaptive MoR Routers (`M22`, `M22B`, `M25`):** Collapsed to `R=1` three consecutive times despite bounded-tanh & budget losses.
- **Asymmetric Narrow Inner-Loop FFNs (`M26`):** Shrinking inner-loop FFNs (`1024 -> 640`) hurt `2 KB` BPB by `+0.015` and killed `R=3` over `R=2`.
- **DeepSeek `mHC` `n=2` Dual-Stream Core (`M28 Lab D`):** Regressed speed (`-17%`), RAM (`+0.47 GB`), BPB, and Passkey because `PARCAE` already performs contractive residual mixing.
- **Pure-$O(1)$ Gated DeltaNet Replacing Global-NoPE (`M23 V11c`):** Lost `-0.296 BPB` on `8 KB` exact code copying (needs hybrid global memory or selective summary retrieval).

## 5. Quick Verification Commands
```bash
# Run core v13 unit & parity tests (~5s total)
.venv/bin/pytest -v tests/test_m28b_v13.py tests/test_m29a_v13_250m.py tests/test_m29b_v13_18m.py
```
