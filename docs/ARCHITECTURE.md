# BReC-v13 Technical Architecture Specification

`BReC-v13` is a **weight-tied depth-recurrent hybrid Transformer** (`brec/morphloop_v13.py`) designed for high parameter efficiency, low KV memory, and zero-shot length extrapolation.

## 1. Forward Pass Dataflow

```text
token_ids (B, L)
  └─> Folded CharHead-8k (E_eff = E_id + char_alpha * MLP_16B(token_bytes)) [0 decode cost]
  └─> Prelude: SWA-128 RoPE + Canon-k4 (emits h0 and raw Value V0)
  └─> Loop 0 Local: SWA-128 RoPE + Canon-k4 + V0 Residual -> h_mid0
  └─> Depth-2 Global-NoPE KV Bank (built ONCE from h_mid0 + V0, prepended with 1 learned Sink KV)
  └─> Recurrent Core (R=3 weight-tied passes, 1/R residual scaling):
        h_in = sigmoid(decay) * h + sigmoid(dt) * W_inj(RMSNorm(h0))   [PARCAE, r >= 1]
        h_mid = LoopLocal_SWA128(h_in, V0)                              [Canon-k4 + V0]
        h_out = LoopGlobal_NoPE_SSMaxSink(h_mid, [sink, gk], [sink, gv])[Hoisted mask & log_pos]
        h = h_in + step_scale * (h_out - h_in)
  └─> Coda: SWA-128 RoPE + Canon-k4 + V0 Residual
  └─> RMSNorm -> Tied LM Head (@ E_eff.T) + Soft-MTP (K=1)
```

## 2. Key Architectural Components

1. **16-Byte Full-Rank CharHead-8k:** Combines factorized token IDs (`id_rank = d/2`) with a 16-byte spelling encoder (`char_hidden = d/2`) on digit-atomic `mc8k_v3`. Folds into a single `E_eff` matrix at inference (zero decode overhead).
2. **Canon-k4 Residual Depthwise Causal Convolutions (`brec/morphloop_v13_lab.py`):** Zero-initialized 4-tap depthwise causal convolutions placed pre-Attention (Canon-A) and pre-FFN (Canon-C) to fuse adjacent subwords, brackets, and digits before attention. Uses only 3 cached tokens per block (~36 KB total at inference).
3. **Cross-Layer V0 Value Residuals:** Mixes a learned per-KV-head fraction $\sigma(\text{v\_res\_logit})$ of Prelude's raw Value tensor $V_0$ into `loop_local`, `Global-NoPE`, and `coda`—preserving crisp raw token identity across loops at zero extra KV-cache bytes.
4. **Hoisted SSMax-Sink Depth-2 Global-NoPE:** A single position-free (NoPE) global KV bank projected after Prelude + Loop-0 Local, prepended with 1 learned unmasked Attention Sink, and queried with SSMax scaling $q \cdot (1 + \text{softplus}(s) \cdot \log(1 + \text{pos} / 128))$. Hoisting `[sink, KV]`, `g_mask`, and `log_pos` outside the $R=3$ loop avoids redundant recomputation inside `mx.checkpoint`.
5. **Step-Invariant PARCAE + 1/R Scaling:** Contractive input injection prevents state drift across loops while $1/R$ residual scaling counters correlated $\Theta(R)$ norm growth in weight-tied layers.
6. **Optimization & Curriculum:** `NorMuon` (Newton-Schulz + per-neuron row-variance normalization preserving Frobenius norm) on 2D hidden matrices + `AdamW` on embeddings/Canon/scalars/norms; 10% R=1 -> 10% R=2 -> 80% R=3 Progressive Loop Curriculum + gentle 1-sequence anytime CE (`0.04 / 0.08`, zero `halt_head`); True FP32-Master + BF16-Compute AMP.

## 3. Model Configurations

| Preset | d_model | n_heads | n_kv_heads | d_ffn | id_rank / char_hidden | Total Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-v13-7M** | 384 | 6 | 2 | 1024 | 192 / 192 | 6.84M |
| **BReC-v13-18M** | 640 | 10 | 5 | 1920 | 320 / 320 | 18.78M |
| **BReC-v13-50M (Planned)** | 896 | 14 | 7 (or 4 w/ 16h) | 2560 | 448 / 448 | ~50M |
