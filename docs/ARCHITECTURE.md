# BReC-v14 Technical Architecture Specification

`BReC-v14` (`brec/brec_v14.py`) is a **Dual-Memory, Weight-Tied Depth-Recurrent Hybrid Transformer** designed for high parameter efficiency, tiny KV memory, strong algorithmic reasoning, and zero-shot length extrapolation on Apple Silicon (MLX).

## 1. Forward Pass Dataflow

```text
token_ids (B, L)
  └─> Folded CharHead-8k/16k (E_eff = E_id + char_alpha * MLP_16B(token_bytes)) [0 decode cost]
  └─> Prelude: SWA-128 RoPE + Canon-k4 (emits h_pre and raw Value V0)
  └─> Dual-Memory Pillar 1: Decoupled FG2-GDN+ Associative State Branch
        S_t = alpha_t * S_{t-1} * (I - beta_k_t k_t k_t^T) + beta_v_t v_t k_t^T
        (Exact 5-step C=32 chunkwise-WY for training/prefill; O(1) recurrent step for decode)
  └─> h0 -> Loop 0 Local (SWA-128 RoPE + Canon-k4 + V0) -> h_mid0
  └─> Dual-Memory Pillar 2: Depth-2 Global-NoPE KV Bank (built ONCE + 1 Sink KV)
  └─> Recurrent Core (R=3 weight-tied passes, 1/R residual scaling):
        h_in = sigmoid(decay) * h + sigmoid(dt) * W_inj(RMSNorm(h0))   [PARCAE]
        h_mid = LoopLocal_SWA128(h_in, V0)                              [Canon-k4 + V0]
        h_out = LoopGlobal_NoPE_SSMaxSink(h_mid, [sink,gk], [sink,gv])[Hoisted]
        h = h_in + step_scale * (h_out - h_in)
  └─> Coda: SWA-128 RoPE + Canon-k4 + V0 Residual
  └─> RMSNorm -> Tied LM Head (@ E_eff.T) + Soft-MTP (K=1)
```

## 2. Why Dual-Memory + Channel-Gated PARCAE Works

1. **Two Complementary Memory Systems:**
   - **Pillar 1 (`FG2-GDN+` Associative State):** Maintains a fixed-size 16 KB (7M) / 24 KB (18M) FP32 matrix memory $S_t$ with decoupled erase ($\beta_k$) and write ($\beta_v$) gates, tracking variable bindings, passkeys, and state transitions across arbitrary distances without growing with sequence length.
   - **Pillar 2 (`Depth-2 Global-NoPE` + `SSMax-Sink`):** Provides exact verbatim token lookup over a single position-free KV bank projected after Prelude + FG2 + Loop-0 Local, preventing the exact-copy collapse of pure linear-RNN models (`M23 V11c`).
2. **Per-Channel PARCAE Re-Injection:** Unlike scalar loop residuals (`InfiLoop`, `M30C`), PARCAE's $D$ independent decay/dt channel gates preserve `FG2-GDN+`'s associative readout cleanly across Loops 1–3.
3. **16-Byte Full-Rank CharHead + Canon-k4 + V0 Value Residuals:** Captures subword spelling and 4-token local n-grams while piping crisp raw $V_0$ token identity into deeper attention blocks at zero extra KV cost.
4. **AMP-Safe Training (`brec/amp_trainer.py`):** 1-D `(1,)` scalars (`char_alpha`, `step_scale`), True FP32-Master + BF16-Compute AMP, NorMuon + AdamW, 10/10/80 Progressive R=1->2->3, and gentle 1-seq Anytime CE (`0.04/0.08`).

## 3. Model Configurations

| Preset | d_model | n_heads | n_kv_heads | d_ffn | fg2_heads x d | Vocab | Total Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-v14-7M** | 384 | 6 | 2 | 1024 | 4 x 32 (16 KB) | 8,192 | 7.04M |
| **BReC-v14-18M** | 640 | 10 | 5 | 1920 | 6 x 32 (24 KB) | 8,192 | 19.29M |
| **BReC-v14-39M** *(current 50m preset)* | 896 | 14 | 7 | 2560 | 8 x 32 (32 KB) | 16,384 | 38.94M |
| **BReC-v14-50M** *(next weekend target)* | 1024 | 16 | 8 | 2816 | 8 x 32 (32 KB) | 16,384 | ~50.5M |
