# Chronological Research Log (Milestones 1–29B)

A transparent record of every major architectural pivot, what worked, and what failed.

## Phase 1: Byte-Level Dynamic Chunking & Early Recurrence (M1–M7)
- **M1–M3:** Built original `BReC` (byte encoder -> dynamic boundary chunker -> Parcae/ARLoop recurrent core -> Soft-MTP) on Apple MLX; proved compiled parity, power-of-2 Metal SDPA tiling (`max_chunks=512`), and lossless *BeNice!* 1x shared KV.
- **M4–M6:** Tested `O(1)` byte n-gram hash memories (`ByteHash` / `ByteGram`). Learned that byte-level chunking + hash tables lost too much throughput and struggled to match clean subword baselines per unit compute.

## Phase 2: `CharHead-8k` & `MorphLoop` Breakthrough (M8–M20)
- **M8–M14:** Replaced raw byte chunking with digit-atomic `mc8k_v3` + full-rank factorized `CharHead-8k` (zero decode cost via `E_eff`) and `Muon` optimizer.
- **M15B (`MorphLoop-v2-7M`):** Weight-tied `R=3` recurrent core with `SWA-128` rings + 1 pinned global KV bank (`6.66M` params). Matched much larger dense models at `2 KB`.
- **M18 (Sparse MoE — DEAD END):** Regressed quality and slowed M4 Max single-token decode by 30%.
- **M19–M20 (`MorphLoop-Ada-v2`):** Introduced **Depth-2 Global KV** (projected after `Prelude + Loop-0 Local`), rebalanced gentle anytime supervision (`0.04/0.08`), and sync-free compiled `Fused R=2/R=3` decode kernels.

## Phase 3: Long-Context Extrapolation & Honest Symmetric Controls (M21–M27)
- **M21 (`BReC-v11a`):** Switched Global KV to `NoPE` + contractive `PARCAE` + `mx.checkpoint` — unlocked massive `8 KB` length extrapolation (`-1.0 BPB` vs RoPE dense Transformers) at `3.6 GB` FP32 RAM.
- **M22 / M22B / M25 (Token-Level MoR — DEAD END):** Three attempts at token-level Mixture-of-Recursions all collapsed to `R=1`.
- **M23 (`V11c` Gated DeltaNet — PARTIAL DEAD END):** Pure `O(1)` 464 KB state lost `-0.296 BPB` on `8 KB` exact code copying.
- **M25 / M25B (Honest Control Audit):** Caught an embedding-to-Muon filter bug in initial `B0-Muon` controls; re-ran fixed `B0-Muon-16k` (`19.03M`) and `B0-Muon-mc8k` (`15.88M`) at `251.66 MB` for 100% honest comparison. Also identified pure-BF16 Muon rounding stall in `v11-Final-18M`.
- **M26 / M26B (`BReC-v12.1`):** Bundled `v12` regressed due to narrow inner FFNs (`640`) & elastic depth; isolating cleanly in `v12.1` proved **Hoisted `SSMax` + 1 Attention Sink + `16B CharHead-8k`** (`3.44 GB` RAM, `3.20 BPB` 8K Passkey).
- **M27 (1:1 Iso-Param Showdown @ `251.66 MB`):** Added `B0-Muon-7M` (`6.89M`). `BReC-v12.1-7M` (`6.83M`) swept `B0-Muon-7M` on every quality, memory, and reasoning metric (`0.8681` vs `0.9165` Code2K, `0.6671` vs `1.6463` Code8K, `76.5%` vs `58.0%` Algo ID, `5.2x` less KV), while transparently showing `2.05x` slower training speed than a flat `d=256` Transformer.
- **Chatbot SFT v2:** Fixed looping (`1,095–1,429 tok/s`, clean unseen config lookup), but exposed format brittleness when transferring pretrained math (`100%` `ADD`) to natural-language chat (`245+318=560`).

## Phase 4: `BReC-v13` Super-Additive Breakthrough & Flagship `18M` (M28–M29B)
- **M28 (4-Way Isolated Lab @ `50.33 MB`):**
  - Lab A (`Prog R=1->2->3 + 1/R`): `+26.4%` training speedup (`134.8K B/s`) -> **PROMOTED**
  - Lab B (`Canon-k4 + V0 Residual`): `2.4x` Algo ID jump (`6.5% -> 15.5%`) & sharpest Passkey (`3.28/3.63`) -> **PROMOTED**
  - Lab C (`NorMuon`): Beat `v12.1` everywhere at zero RAM/speed cost -> **PROMOTED**
  - Lab D (`mHC` `n=2`): Regressed speed, RAM, BPB, Passkey -> **REJECTED**
- **M28B (`BReC-v13` Fusion @ `50.33 MB`):** Super-additive win (`1.0888` Code2K, `0.8869` Code8K, `1.6546` Edu2K, `113K B/s`).
- **M29A (`BReC-v13-7M` @ `251.66 MB`):** New `7M` records (`0.8634` Code2K, `0.6571` Code8K, `1.4510` Edu2K) and `8 KB` Passkey breakthrough (`2.51 -> 2.02 BPB`). Diagnosed `25/25/50` late `R=3` start causing `Algo ID = 60.0%`.
- **M29B (`BReC-v13-18M` @ `503.32 MB`, True FP32-Master AMP):** Fixed `Algo ID` to **`84.5%`** via `10/10/80` + gentle anytime, hit **`0.5654` Code 8K**, **`0.7731` Code 2K**, **`1.3483` Edu 2K**, and **`1.92 GB` peak RAM**. Discovered and documented MLX's `mx.compile` 0-dim scalar BF16 FP16-bit bug (`char_alpha`/`step_scale` clamped to `~0.044`, recovered exact checkpoint to 4 decimal places via `scripts/repair_and_eval_m29b.py`).
