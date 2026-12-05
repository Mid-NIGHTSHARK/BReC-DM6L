# AGENTS.md — AI Researcher & Coding Agent Handoff Guide

Read this file first before modifying code or proposing experiments.

## 1. Research Mission
Build a genuinely novel, open-source LLM architecture from scratch on Apple Silicon (MLX) that achieves:
1. **Far fewer parameters** (~2.3x–2.8x smaller than dense Transformers at matched quality)
2. **Higher data efficiency** (extract more structure & reasoning per megabyte)
3. **Far less memory** (both training RAM via FP32-Master AMP and live inference KV-cache via Dual-Memory SWA + Global-NoPE)
4. **Lower active compute** (still our #1 open research frontier — currently `89.6K B/s` vs `218K B/s` flat 7M)
5. **True generalization** (long-context extrapolation, OOD algorithmic state tracking, zero-shot retrieval, non-brittle chat)

## 2. Current Champion Architecture (`BReC-DM6L-9M`, `v0.15.0-baseline`)
- **Production Model:** `brec/brec_dm6l.py` (`BReCDM6LModel`, `StaticBReCDM6LEngine`; `brec/brec_v14.py` remains the 7M compact weight-tied tier)
- **AMP Trainer & Eval:** `brec/amp_trainer_v2.py` (True FP32-Master + BF16-Compute Resumable AMP, 3-way `wd=0.0`, 100% shuffled epoch packing) & `brec/eval_v2.py` (calibrated 512 KB 2K/4K/8K, 0-leak Algo ID, PK48, compiled BF16 decode)
- **Optimizer:** `brec/normuon.py` (`NorMuon` for 2D hidden weights with `min_dim >= 16` + `AdamW` for embeddings/norms/biases/scalars/Canon/FG2 gates)
- **Active Benchmarks:** See `BASELINE.md` for exact numbers and promotion gates.
- **Core Stack:**
  1. `16`-byte full-rank factorized `CharHead-8k` (`mc8k_v3` digit-atomic tokenizer; folds into `E_eff` at 0 decode cost)
  2. `Prelude` (SWA-128 RoPE + `Canon-k4`, emits `V0`) -> **Associative `FG2-GDN+` State Branch** (exact 5-step C=32 chunkwise-WY parallel training / $O(1)$ recurrent decode, `16 KB` FP32 state)
  3. **Depth-2 `Global-NoPE` + Hoisted `SSMax` + 1 Learned Attention Sink** (single global KV bank projected after `Prelude + FG2 + Loop-0 Local`)
  4. `RecurrentCore` (`R=3` weight-tied **channel-gated `PARCAE`** contractive mixing with `1/R` residual scaling + `Canon-k4` + `V0` Value Residuals) -> `Coda` (SWA-128 RoPE + `Canon-k4` + `V0`)
  5. **Single-pass `Soft-MTP` (`K=1`)** + **Progressive Loop Curriculum (`10/10/80` R=1->2->3)** + **Gentle 1-Seq Anytime CE (`0.04/0.08`, zero `halt_head`)**

## 3. Hard-Won MLX & Engineering Rules (NEVER VIOLATE)
1. **NEVER use 0-dim scalar `mx.array(1.0)` parameters with `mx.compile` + `bfloat16`:** In Apple MLX Metal, casting a 0-dim scalar `float32 -> bfloat16` inside `mx.compile` mis-emits FP16 bits into the BF16 register. **ALWAYS use 1-D shape `(1,)` arrays (`mx.ones((1,), dtype=mx.float32)`) and call `assert_no_zero_dim_params(model)`.**
2. **Mandatory Post-Save Reload Parity Check:** Every training script must assert `abs(live_Code64 - reloaded_Code64) < 0.002` immediately after saving weights.
3. **Metal SDPA GQA Constraint:** `n_heads % n_kv_heads == 0` is strictly enforced by `mx.fast.scaled_dot_product_attention`. Keep `d_head = 64` whenever possible for optimal Metal FlashAttention tiling.
4. **Zero Leak into NorMuon:** `tok_emb`, `id_emb`, `char_emb`, `canon_*.w`, `fg2_gate*`, `fg2_conv*`, `sink_k/v`, `ssmax_s`, and any tensor with `ndim != 2` or `min_dim < 16` MUST go to `AdamW`.
5. **Discrete Index Selection (`argpartition`/`argmax`) Requires `mx.stop_gradient(...)`** before `take_along_axis` or gather inside `nn.value_and_grad`.
6. **Always Use True FP32-Master + BF16-Compute AMP** (never train with pure BF16 weights — causes low-LR Muon rounding stalls).
7. **Single-Variable Ablations Only & Mandatory Pre-Flight Tests:** Isolate new ideas at `50.33 MB` (`~9 min`) before fusing; never skip causality, checkpoint parity, decode parity, or compiled AMP tests.
8. **Immutable Core Files:** Do not silently rewrite historical files in `brec/` when testing a new variant—create a new versioned module until it beats `BASELINE.md` and is promoted.

## 4. Confirmed Dead-Ends (Do NOT Re-Propose Without a Fundamentally New Mechanism)
- **Sparse MoE on M4 Max (`M18`):** Underperformed dense recurrence and slowed single-token Metal decode by 30%.
- **Token-Level Adaptive MoR Routers (`M22`, `M22B`, `M25`):** Collapsed to `R=1` three consecutive times.
- **Asymmetric Narrow Inner-Loop FFNs (`M26`):** Shrinking inner-loop FFNs (`1024 -> 640`) hurt `2 KB` BPB and killed `R=3`.
- **DeepSeek `mHC` `n=2` Dual-Stream Core (`M28 Lab D`):** Regressed speed, RAM, BPB, and Passkey vs `PARCAE`.
- **Pure-$O(1)$ Gated DeltaNet *Replacing* Global-NoPE (`M23 V11c`):** Lost `-0.296 BPB` on `8 KB` exact copying (must be paired *with* Global-NoPE as in `BReC-v14`, never replace it outright).
- **Step-Specialized FFN Adapters Inside PARCAE Recurrence (`M43`):** Adding per-loop Rank-128 FFN adapters improved BPB (`-0.0077`) but broke loop-invariant state tracking (Clean Algo ID `78.0% -> 70.5%`, `var_trace` `92.4% -> 72.7%`) and slowed decode (`961 tok/s`).
- **Mid-Depth 2nd FG2-GDN+ Branch in 6L (`M45`):** Adding a second `FG2-GDN+` after `Global_2 + Local_3` slowed training (`-8.1%`) and decode (`-3.0%`), added `+140 MB` RAM, gave negligible Code 2K gain (`-0.0012`), and regressed Algo ID/OOD (`77.5% / 14.0%`). Keep single Prelude `FG2-GDN+`.
- **Delta Attention Residuals Replacing `V0` Mixing (`M54-A`):** Softmax routing over 12 sublayer deltas caused `+69%` RAM (`2.69 GB`), `-24%` train speed, `-22%` 8K decode (`825 tok/s`), and collapsed Algo OOD (`22.5% -> 13.5%`). Keep `V0`.
- **Causal Left-to-Right Abacus Embeddings on MSB-First Addition (`M46`):** Aligns MSB instead of LSB (`0.0%` OOD 6–8 digit add, `-8.5%` total OOD, `+230 MB` RAM, `+4.2ms` prefill). Use LSB-first reversed-digit CoT during SFT instead.
- **Scalar-Weighted `InfiLoop` Paired With `FG2-GDN+` (`M30C`):** Scalar temporal decay washed out `FG2-GDN+`'s associative memory channels (`8K Passkey 2.75 -> 4.26`); keep channel-gated `PARCAE`.
- **Top-K Latent Memory `Lngram` (`M30B Lab C`):** Bloated RAM (`+59%`), halved `Algo ID`, and lost to `FG2-GDN+` even on English.
- **Aggressive 4:1 Global Pooling `C-KSA` (`M30B Lab D`):** Blurs exact identifier copying (`+0.141 BPB` at `8 KB`).
- **Stacking QKV Conv-k4 + Householder $\beta_k \in (0,2)$ on top of `Prelude` `Canon-k4` (`M31-A`):** Smeared associative keys (`8K Passkey 2.75 -> 3.87`).
- **Channel-Wise KDA-FG2 in Prelude (`M40`):** Beat v14 at 50.33 MB (2.55 tok/param) but inverted at 251.66 MB (Code 8K 0.6558 vs 0.6507, Passkey 8K 4.67 vs 2.48, SSMax 0.454 vs 0.519, -4.3% train speed, -4.9% R3 decode).

## 5. Quick Verification Commands
```bash
# Run core v13.1 + v14 verification suite (~4s total)
.venv/bin/pytest -v tests/test_m30a_v13_1_amp.py tests/test_m32_v14.py
```
- **QKV ShortConv-k4 Inside `FG2-GDN2-Neg` (`M60-A`):** Smearing `Q/K/V` across 4 tokens improved Code 2K (`0.8176`) but blurred discrete variable bindings inside the negative-eigenvalue state matrix, collapsing `Algo OOD` (`30.5% -> 16.0%`) and `mod_chain` (`49.3% -> 38.8%`). Keep `FG2` QKV 1-token sharp.
