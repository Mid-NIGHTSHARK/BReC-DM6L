# Chronological Research Log (Milestones 1–32)

A transparent record of every major architectural pivot, what worked, and what failed.

## Phase 1: Byte-Level Dynamic Chunking & Early Recurrence (M1–M7)
- **M1–M3:** Built original `BReC` (byte encoder -> dynamic boundary chunker -> Parcae/ARLoop recurrent core -> Soft-MTP) on Apple MLX; proved compiled parity, power-of-2 Metal SDPA tiling (`max_chunks=512`), and lossless *BeNice!* 1x shared KV.
- **M4–M6:** Tested `O(1)` byte n-gram hash memories (`ByteHash` / `ByteGram`). Byte chunking + hash tables lost throughput and trailed clean subword baselines per unit compute.

## Phase 2: `CharHead-8k` & `MorphLoop` Breakthrough (M8–M20)
- **M8–M14:** Replaced raw byte chunking with digit-atomic `mc8k_v3` + full-rank factorized `CharHead-8k` (zero decode cost via `E_eff`) and `Muon` optimizer.
- **M15B (`MorphLoop-v2-7M`):** Weight-tied `R=3` recurrent core with `SWA-128` rings + 1 pinned global KV bank (`6.66M` params).
- **M18 (Sparse MoE — DEAD END):** Regressed quality and slowed M4 Max single-token decode by 30%.
- **M19–M20 (`MorphLoop-Ada-v2`):** Introduced **Depth-2 Global KV**, gentle anytime supervision (`0.04/0.08`), and sync-free compiled `Fused R=2/R=3` decode kernels.

## Phase 3: Long-Context Extrapolation & Honest Symmetric Controls (M21–M27)
- **M21 (`BReC-v11a`):** Switched Global KV to `NoPE` + contractive `PARCAE` + `mx.checkpoint` — unlocked massive `8 KB` extrapolation (`-1.0 BPB` vs RoPE dense Transformers).
- **M22 / M22B / M25 (Token-Level MoR — DEAD END):** Three attempts at token-level MoR collapsed to `R=1`.
- **M23 (`V11c` Pure Gated DeltaNet — PARTIAL DEAD END):** Pure `O(1)` 464 KB state lost `-0.296 BPB` on `8 KB` exact code copying.
- **M25–M27 (Honest Controls & `BReC-v12.1`):** Fixed embedding-to-Muon filter in `B0-Muon` controls; isolated **Hoisted `SSMax` + 1 Attention Sink + `16B CharHead-8k`** (`BReC-v12.1`). In 1:1 `251.66 MB` showdown, `6.83M v12.1` swept `6.89M B0-Muon-7M` on quality, 8K extrapolation, Algo ID (`76.5%` vs `58.0%`), and KV (`5.2x` smaller).

## Phase 4: `BReC-v13` Super-Additive Fusion & Flagship `18M` (M28–M30A)
- **M28 / M28B / M29A (`BReC-v13`):** Fused `NorMuon` + `Canon-k4` + `V0` Value Residuals + `1/R` + Progressive `R=1->2->3`. Hit `0.8634` Code 2K, `0.6571` Code 8K, `2.51/2.02` Passkey at `7M / 252 MB`.
- **M29B (`BReC-v13-18M` @ `503.32 MB`, True FP32-Master AMP):** Hit `0.7731` Code 2K, `0.5654` Code 8K, `1.3483` Edu 2K, `84.5%` Algo ID, and `1.92 GB` RAM (`-56%`). Discovered MLX's `mx.compile` 0-dim scalar BF16 FP16-bit bug and recovered exact checkpoint (`scripts/repair_and_eval_m29b.py`).
- **M30A (`BReC-v13.1`):** Permanent 1-D `(1,)` scalar fix + crash-proof resumable AMP trainer (`brec/amp_trainer.py`) + mandatory `0.00000` live-vs-reload parity gate (`1.99 GB` RAM, `13.0%` Algo ID @ `50 MB`).

## Phase 5: `BReC-v14` Dual-Memory Breakthrough & Promotion (M30B–M32)
- **M30B (4-Way Innovation Lab @ `50.33 MB` AMP):**
  - `Lab B` (`PARCAE + Prelude FG2-GDN+`): Decisive champion (`1.0795` Code 2K, `0.8803` Code 8K, `1.6455` Edu 2K, `15.0%` Algo ID, **`2.61/2.75` Passkey**).
  - `Lab A` (`InfiLoop`): Beat anchor solo (`-0.15M` params, `+0.0161` R4 drift).
  - `Lab C` (`Lngram`) & `Lab D` (`C-KSA 4:1`): Cut (`+1.17 GB` RAM / `-7%` Algo; `+0.141` 8K BPB loss).
- **M30C (`InfiLoop + FG2` Fusion — NEGATIVE INTERACTION):** Scalar decay washed out `FG2-GDN+` channels (`8K Passkey 2.75 -> 4.26`); kept channel-gated `PARCAE`.
- **M31 (3-Way `FG2-GDN+` Mastery & Compute Lab):** Proved simple `PARCAE + Prelude FG2-GDN+` beats heavier `FG2-GDN++` (`31-A`) and Dual-End `FG2` (`31-B`), while **Native `R=2` (`31-C`)** unlocked a `101.7K B/s`, `1.90 GB` fast-compute preset (`1.0770` Code 2K, trading Algo ID).
- **M32 (`BReC-v14-7M` Official `251.66 MB` Promotion — `v0.14.0-baseline`):** `7.04M` `BReC-v14` swept every `7M` record (**`0.8532` Code 2K, `0.6507` Code 8K, `1.4423` Edu 2K, `79.0%` Algo ID, `2.35/2.48` Passkey, `2.20 GB` RAM, `1,215/1,041 tok/s`**), beating `2.26x` larger `15.88M B0-Muon-mc8k` on `Algo ID` (`79.0%` vs `77.5%`) and matching it within `+0.0029 BPB` at `2 KB`.

## Milestone 40 — BReC-v15-7M (Zero-6D KDA-FG2) 251.66 MB Showdown — REJECTED
- **Result (`runs/m25_overnight/GRAND_SHOWDOWN_M40.md`):** `7.09M` params, `2.19 GB` RAM, `85,668 B/s` (`-4.3%` vs v14), `Code 2K = 0.8496` (`-0.0036`), `Code 8K = 0.6558` (`+0.0051` regression), `Edu 2K = 1.4413` (`-0.0010`), `Algo ID = 78.5%` (`-0.5%`), `Passkey 1K/8K = 2.80 / 4.67` (`+0.45 / +2.19` regression), `Decode R2/R3 = 1,175 / 990 tok/s` (`-3.3% / -4.9%`).
- **Root Cause:** Channel-wise KDA-FG2 in Prelude grabbed early loss during R=1/R=2 (`Code64 = 1.0564` vs v14 `1.0764` at 50 MB) but starved Depth-2 Global-NoPE of gradient pressure (`SSMax = 0.454` vs v14 `0.519`, `-12.5%`). By 125 MB, v14 overtook v15 on validation.
- **Decision:** **REJECTED.** Keep `v0.14.0-baseline` locked. Retire single-seed `50.33 MB` promotion gates (require `125 MB` confirmation + `251.66 MB` showdown).

## Milestone 43 — Dual-Memory Attribution & StepFFN 251.66 MB Showdown
- **Watershed Attribution (`B0-Fair-Hybrid-11M + FG2-GDN+`, 11.44M):** Adding only Prelude `FG2-GDN+` (`+0.20M`) to untied `11.24M` lifted Clean Algo ID from `70.0% -> 78.0%` (`var_trace 95.5%` all-time 252 MB record, OOD `13.0% -> 16.5%`), dropped Passkey BPB `3.46/3.71 -> 2.58/2.92`, and set all-time `251.66 MB` records on Code 2K (`0.8212`), matched 512 KB Code 8K (`0.6898`), and Edu 2K (`1.4084`) at `2.06 GB` RAM and `1,276 KB` KV. Proves Dual-Memory (`FG2-GDN+` + `Depth-2 Global-NoPE`)—not weight-tied PARCAE recurrence—drives our reasoning and extrapolation gains.
- **`BReC-v14-StepFFN-7.6M` — REJECTED:** Improved Code 2K (`0.8475 -> 0.8398`) and Edu 2K (`1.4401 -> 1.4326`), but collapsed Clean Algo ID (`78.0% -> 70.5%`, `var_trace 92.4% -> 72.7%`), increased RAM (`2.23 GB`), and slowed R3 decode (`961 tok/s`).

## Milestone 44 — Dual-Memory Pareto Frontier & `v0.15.0-baseline` Promotion (`BReC-DM6L-9M`)
- **Flagship Winner (`BReC-DM6L-9M`, 9.17M — PROMOTED to `v0.15.0-baseline`):** Swept `v0.14.1` (`BReC-v14-Clean-7M`) across every pillar: Code 2K `0.8353` (`-0.0122`), Edu 2K `1.4233` (`-0.0168`), Clean Algo ID **`80.0%`** (`var_trace 95.5%`, `mod_chain 44.8%`), Algo OOD **`22.5%`** (all-time 252 MB record, beating 503 MB 18M's `17.5%`), Train RAM **`1.59 GB`** (`-580 MB`), Train Speed **`97,530 B/s`** (`+10.3%`), 8K KV **`1,203 KB`** (`-73 KB`), and BF16 8K decode **`1,062 tok/s` / `9.8ms` prefill**.
- **7M Iso-Param Control (`FairHybrid-8L-7M + FG2`, 7.04M, `d=256`):** Scored `0.8637` Code 2K, `73.0%` Algo ID, `915 tok/s` decode — proving narrow `d=256` untied models lose to `d=384` weight-tied `BReC-v14-Clean-7M` (`0.8475`, `78.0%`, `1,047 tok/s`), which stays locked as our 7M Compact Tier champion.

## Milestone 45 — BReC-DM6L Frontier Upgrades (`WideFFN-11M` & `DualFG2-9.4M`) @ 251.66 MB
- **`BReC-DM6L-WideFFN-11M` (6L, `d_ffn=1408`, 10.94M — Held for 18M/50M Scaling):** Crushed compression (`0.8243` Code 2K, `0.6927` Code 8K, `1.4119` Edu 2K — nearly matching 8L `11.44M` at `-390 MB` RAM and `+12.4%` faster training) with **ZERO BF16 decode latency penalty (`1,063` vs `1,062 tok/s`, `+16%` faster than 8L)**, but dipped on Clean Algo ID/OOD (`75.5% / 15.5%` vs v0.15.0 `80.0% / 22.5%`). Kept as our scaling FFN preset; `v0.15.0-baseline` stays locked at 252 MB.
- **`BReC-DM6L-DualFG2-9.4M` (2-Hop FG2 — REJECTED):** Negligible BPB gain (`0.8341` vs `0.8353` Code 2K) at `-8.1%` train speed, `+140 MB` RAM, `-3.0%` decode, and lower reasoning (`77.5% / 14.0%`). Confirmed single Prelude `FG2-GDN+` is optimal.

## Milestone 46 — Causal Random-Offset Abacus on `BReC-DM6L-9M` @ 251.66 MB — REJECTED
- **Result (`runs/m25_overnight/M46_ABACUS_SHOWDOWN.md`):** `9.18M` params, `1.82 GB` RAM (`+230 MB`), `95,743 B/s`, `Code 2K = 0.8369` (`+0.0016`), `Edu 2K = 1.4241` (`+0.0008`), `Clean Algo ID = 80.5%` (`mod_chain 50.8%`), `Algo OOD = 14.0%` (`-8.5%` vs v0.15.0 `22.5%`), **`OOD multi_digit_add = 0.0%`**, `Decode 8K = 1,048 tok/s` (`14.0ms` prefill).
- **Root Cause:** Causal left-to-right Abacus aligns MSB (`10^{n-1}`), NOT LSB (`10^0`), and carry overflow shifts every answer digit index by `+1` on MSB-first addition (`ADD a + b = c`). True OOD carry arithmetic requires LSB-first (reversed) digit order during math SFT/CoT.
- **Decision:** **REJECTED.** Keep `v0.15.0-baseline` (`BReC-DM6L-9M`) locked; advance to Flagship `18M` (`503.32 MB`) scale-up.

## Milestone 47A — Flagship `BReC-DM6L-18M` (`503.32 MB`) Scale-Up — PROMOTED (`v0.15.0-18m-flagship`)
- **Result (`runs/m25_overnight/M47_18M_FLAGSHIP.md`):** `18.65M` params (`6L, d=512, 8h/4kv, d_head=64, d_ffn=1792, FG2=6x32`), `2.12 GB` RAM, **`64,602 B/s`** (`129.8m`, `+35.8%` faster than `BReC-v13-18M`), **`2,380 KB`** 8 KB KV (`-23.7%` vs `v13-18M`), **`0.7305` Code 2K Full** (`-0.0426` BPB vs `v13-18M`), **`0.6172` Matched 512 KB Code 8K** (`-0.1500` $\Delta$), **`1.3220` Edu 2K Full** (`-0.0263` BPB vs `v13-18M`), **`83.5%` Zero-Leak 500M Algo ID** (`100.0%` add, **`100.0%` var_trace** — first in project history; `86.0%` on 250M clean split), **`20.0%` OOD** (`35.2%` var_trace record), and **`1,051 tok/s` compiled BF16 8 KB decode** (`14.1ms` prefill — matching 9M decode speed at 2× params).

## Milestone 47B — 1:1 Iso-Param Dense Control `B0-Standard-18M` (`503.32 MB`) — Complete 18M Victory
- **Result (`runs/m25_overnight/M47_18M_FLAGSHIP.md`):** Under 100% identical `mix_500mb` + `mc8k_v3` + `AMP v2` + `NorMuon` + `3-Way wd=0.0` + `Soft-MTP` + `eval_v2`, `18.65M` `BReC-DM6L-18M` defeated `18.62M` `B0-Standard-18M` on **Code 2K (`0.7305` vs `0.7557`, `-0.0252`)**, **Matched 512 KB Code 8K (`0.6172` vs `1.4607`, `-0.8435`)**, **Edu 2K (`1.3220` vs `1.3360`)**, **Zero-Leak 500M Algo ID (`83.5%` vs `75.5%`, `mod_chain 50.8%` vs `26.9%`)**, **Algo OOD (`20.0%` vs `18.5%`)**, **Train RAM (`2.12` vs `2.69 GB`)**, **8 KB KV (`2,380` vs `14,456 KB`, `6.07×` smaller)**, and **Compiled BF16 8 KB Decode (`1,051` vs `686 tok/s`, `+53.2%` faster)**.

## Milestone 48 — 18M Head-to-Head SFT v3: Zero-Shot 8 KB Retrieval Landslide (`100%` vs `0%`)
- **Zero-Shot 4× Retrieval (`runs/m25_overnight/M48_18M_CAPABILITIES.md`):** Trained strictly on `<= 1.65 KB` disjoint variable lookups (`seq_len=736`, 45% pretraining replay), **`BReC-DM6L-18M + SFT v3`** achieved **`100.0% / 100.0% / 100.0%`** exact match on 1K / 4K / 8K Hard Mid-Document Distractor Needle and **`91.7% / 79.2% / 93.8%`** on unseen `passkey_v2` (while lifting base 0-leak 500M Algo ID from `83.5% -> 85.5%`). Identically trained **`B0-Standard-18M + SFT v3`** collapsed to **`0.0% / 0.0%`** at 4K and 8K on both benchmarks.
- **OOD CoT Diagnostic:** On unseen 7-digit `RADD`, `BReC` aligned and computed all 4 of the first 4 digit pairs with 100% accuracy before stopping at step 4 due to the lack of a remaining-tape cursor in cursor-less CoT; `MOD_COT ... ->` collided with base `mod_chain` (`-> <digit>`). Addressed in Milestone 49 via pure Markov Tape-Popping CoT (`POP_ADD`, `POP_MOD`, `POP_TRACE`).

## Milestone 49 — 32 KB Zero-Shot Ceiling, Markov OOD CoT, & `50M` Hardware Matrix
- **Part A — Extreme `16×` Context Extrapolation (`BReC-DM6L-18M + SFT v3`, trained `<= 2 KB`):** Achieved **`100.0%` Hard Mid-Doc Distractor Needle EM at `1K, 4K, 8K, 16K, AND 32K`** (`16×` beyond training length, `100%` digit accuracy), while matched `512 KB` Code BPB improved monotonically `0.7960 (2K) -> 0.7140 (4K) -> 0.6424 (8K) -> 0.6007 (16K)`.
- **Part B — Markov Tape-Popping CoT (`1–4` digits/hops train):** Reached **`99.2%` ID mean EM** (`POP_ADD 100%`, `POP_MOD 100%`, `POP_TRACE 97.5%`), unlocked `10–12`-hop extreme OOD (`POP_MOD 7.5%`, `POP_TRACE 10.0%`), and retained `100.0%` 1K/4K/8K Distractor Needle EM. `POP_ADD` remained `0.0%` OOD due to full-tape string copy length shift.
- **Part C — `50M` (`CharHead-16k`) Hardware Winner:** **`BReC-DM6L-50M-d768 (no_ckpt)`** (`50.61M`, `6L, d=768, 12h/4kv, d_head=64, d_ffn=3584, FG2=8x32`) won every axis: **`3.60 GB` Peak RAM**, **`33,888 B/s`** (`~12 hrs / 1.5 GB`), **`2,407 KB` 8 KB KV** (`6.0×` smaller than 18M dense `B0`), and **`928 tok/s` compiled BF16 8 KB decode** (`+35%` faster than 18M dense `B0`).

## Milestone 50B — Flagship `BReC-DM6L-50M` (`50.61M`, `CharHead-16k`) @ `1,500 MB` (`v0.16.0-50m-flagship`)
- **Attempt #1 Root Cause & Fix:** Unbounded `char_alpha` (`wd=0.0`) climbed `1.0 -> 6.88` on `16k` vocab, blowing up BF16 tied LM-head logits (`NaN` at step 9,499). Fixed permanently with bounded `char_alpha = 2.0 * sigmoid(char_alpha_logit)` in `(0, 2.0)`, training-only logit Z-loss (`1e-4`), width-scaled LR (`1.2e-3 / 7.5e-4`, `warmup=400`), and an instant NaN/spike circuit-breaker.
- **Verified Stabilized `1,500 MB` Results (`runs/m25_overnight/M50_50M_FLAGSHIP.md`):**
  - **Compression & Extrapolation:** `Code 2K Full = 0.6147`, `Edu 2K Full = 1.1801`; matched `512 KB` Code improved monotonically `0.5776 (2K) -> 0.5187 (4K) -> 0.4825 (8K) -> 0.4597 (16K, 8x train length)`.
  - **Zero-Leak Reasoning:** **`99.0%` (`198/200`)** on zero-leak `eval_algo_id_clean_1500m.json` (`multi_digit_add 100.0%`, `var_trace 100.0%`, `mod_chain 97.0%`, `answer_bpb = 0.0055`); non-CoT `Algo OOD = 16.0%`.
  - **Systems & Stability:** **`3.92 GB` Peak RAM** (`no_ckpt`, `42,981 B/s`), **`2,233 KB` 8 KB KV** (`6.47×` smaller than `B0-Standard-18M`, smaller than `18M`'s `2,380 KB`), **`833 tok/s` (`4,787 B/s`) compiled BF16 8K decode** (`23.2ms` prefill), `char_alpha = 0.7514`, `SSMax = 0.2681`, `0.00000` live-vs-reload parity.

## Milestone 51 — Public Zero-Shot Benchmarks & `BReC-DM6L-50M-Instruct` (`SFT v4`)
- **Public Zero-Shot Benchmarks (`runs/m25_overnight/M51_50M_PUBLIC_AND_INSTRUCT.md`):**
  - `BReC-DM6L-50M Base` (`1.5 GB`, `~0.51B` tok): `WikiText-103 BPB = 1.4668`, `LAMBADA-1k EM = 12.2%`, `ARC-Easy = 38.4%` (`35.7%` byte-norm), `SciQ (ctx) = 71.1%`, `WinoGrande = 49.5%`, `HellaSwag-1k = 31.2%` (`34.3%` byte-norm), `PIQA-1k = 56.5%` (note: LAMBADA, HellaSwag, PIQA evaluated on first 1,000 items).
  - `BReC-DM6L-50M-Instruct` (`SFT v4`, 1,500 steps + 40% replay): `WikiText-103 BPB = 1.5382`, `ARC-Easy = 38.7%`, `SciQ = 70.3%`, `WinoGrande = 51.1%`, `HellaSwag-1k = 31.5%`, `PIQA-1k = 56.7%`.
- **Zero-Shot `1 KB -> 16 KB` / `32 KB` Retrieval & Doc Q&A (trained `<= 2 KB`):**
  - `Passkey48 EM (1K/4K/8K)`: **`100.0% / 100.0% / 100.0%`**.
  - `Distractor Needle EM (1K/4K/8K/16K/32K)`: `87.5% / 100.0% / 100.0% / 75.0% / 6.2%` (vs `18M` SFT v3 holding `100%` at `32K`; `50M` SFT v4 allocated fewer retrieval windows in favor of Python/Alpaca QA).
  - `Natural-Language Doc Q&A EM (1K/4K/8K/16K/32K)`: `100.0% / 100.0% / 50.0% / 75.0% / 25.0%`.
  - **Retention:** `0-Leak 1500M Algo ID = 99.0%` (`198/200`), `Code 2K = 0.6725`, `Code 8K = 0.5363`, `Code 16K = 0.5107`.

## Milestone 54 — `BReC-DM6L-v2` Single-Variable Component Shootout (`251.66 MB`)
- **M54-B (`FG2-GDN2-Neg`, `9.26M`) — PROMOTED:** Decoupled channel-wise erase (`b_t in (0,2)` negative eigenvalues) + write (`w_t in (0,1)`) with scalar decay and exact `C=32` block-doubling WY inverse set all-time `251.66 MB` reasoning records: **Clean Algo ID `84.0%`** (`var_trace 100.0%`, `add 100.0%`, `mod_chain 52.2%`), **Algo OOD `33.0%` (`var_trace 64.8%`)**, zero `SSMax` starvation (`0.251` vs `0.252`), `1.61 GB` RAM, `1,203 KB` KV (`0` extra bytes), and **`1,072 tok/s`** 8K decode (`+10 tok/s` faster than `v0.15.0`).
- **M54-C (`Engram-Lite`, `d_ffn=768`, `12.85M` sparse) — PROMOTED (for vectorized fusion):** Cutting dense FFN compute by `25%` (`1024 -> 768`) and adding `O(1)` 2/3-gram conditional memory improved Code 2K (`0.8353 -> 0.8282`), Code 8K (`0.7053 -> 0.7007`), Edu 2K (`1.4233 -> 1.4199`), Algo ID (`80.0% -> 82.5%`), and Algo OOD (`22.5% -> 23.5%`) at `1.65 GB` RAM and `1,205 KB` KV. Minor `-7.2%` decode tax (`985 tok/s`) traced to 8 separate embedding gathers; targeted by Milestone 55 single-table vectorization + `-1.0` gate bias.
- **M54-A (`Delta-AttnRes` replacing `V0`, `9.18M`) — REJECTED:** Blew up RAM (`1.59 -> 2.69 GB`), slowed training (`-24%`) and 8K decode (`825 tok/s`), and regressed Algo ID (`80.0% -> 75.5%`) and Algo OOD (`22.5% -> 13.5%`), proving `V0` value-residual mixing is vital for state-tracking.

## Milestone 55 — `BReC-DM6L-v2` Vectorized Fusion & `multi_digit_add` Forensic Audit (`251.66 MB`)
- **Compression & OOD Breakthrough (`M55-B`, `14.13M`, `6L`):** Matched 8-layer `FairHybrid-11M + FG2` on pure compression (`Code 2K = 0.8216` vs `0.8212`, `Edu 2K = 1.4101` vs `1.4084`) while staying `+13%` faster at 8K decode (`1,034` vs `916 tok/s`, single-table vectorized Engram recovered `+49 tok/s` over M54-C), and set an all-time project **Algo OOD record of `38.5%` (`var_trace OOD = 87.3%`)**.
- **Surgical Anomaly (`multi_digit_add` `100% -> 4.5% / 6.0%`):** Forensic audit (`scripts/diag_m55_add_anomaly.py`) proved high-order digits were exact while trailing carry digits collapsed, caused by `400×` higher digit-gate leakage (`alpha_p10 = 0.1613` vs M54-C's `0.0004`) from coupling `[W_K; W_V]` inside a single NorMuon matrix + negative `gate_bias` drift (`-2.36`) + upstream Engram placement before `FG2-GDN2-Neg`. Addressed in Milestone 56.

## Milestone 56 — `BReC-DM6L-v2.1` Gate Decoupling & Depth Placement Resolution (`251.66 MB`)
- **M56-B (`L0.5` Decoupled `w_k`/`w_v`, `14.13M`):** Cured M55's `multi_digit_add` anomaly (`6% -> 100.0%`), held `var_trace 100.0%` (`80.5%` Clean Algo ID), preserved exact `SSMax = 0.252`, achieved **`1,048 tok/s`** 8K decode (`1,205 KB` KV), and set a **new all-time `251.66 MB` Code 2K record of `0.8198`** (`Code 8K = 0.6933`, `Edu 2K = 1.4092` — beating 8-layer `FairHybrid-11M + FG2` at `+14.4%` faster decode). However, placing Engram before `FG2-GDN2-Neg` lowered OOD `var_trace` to `33.8%`.
- **M56-A (`L1.5` After `local_1`, `14.13M`):** Protecting `FG2-GDN2-Neg` upstream pushed zero-shot **OOD `var_trace` to an all-time record `95.8%` (`68/71`, `37.5%` overall OOD)** with `98.5%` `multi_digit_add`, `0.8229` Code 2K, and `1.4099` Edu 2K — but placing Engram directly in front of `[GlobalKV]` mildly lowered `SSMax` (`0.252 -> 0.219`). Milestone 57 tests the `after_fg2` sweet spot (`local_0 -> FG2 -> Engram -> local_1 -> GlobalKV`) plus `-25%` active-FLOP Shared+Routed Micro-MoE FFNs.

## Milestone 57 — `after_fg2` Placement Audit & Unsorted `gather_mm` Bottleneck (`251.66 MB`)
- **M57-A (`after_fg2`, `14.13M`) — REJECTED:** Placing `VectorizedEngram` between `FG2-GDN2-Neg` and `local_1` raised `SSMax` (`0.269`, `Code 2K = 0.8217`, `Edu 2K = 1.4104`, `1.72 GB` RAM), but interrupted the `FG2 -> local_1` associative handoff, dropping `var_trace` ID (`100% -> 75.8%`, Clean Algo ID `69.5%`) and OOD (`95.8% -> 23.9%`). Confirms `local_0 -> FG2 -> local_1` is an atomic associative unit; Milestone 58 moves Engram to `after_global2`.
- **M57-B (Unsorted `mx.gather_mm` Micro-MoE) — ABORTED AT STEP 0:** Unsorted `rhs_indices` (`sorted_indices=False`) triggered uncoalesced Metal backward scatter (`7.78 GB` RAM, `1,827 B/s`). Replaced with mandatory real-shape Metal preflight before training.

## Milestone 58 — `BReC-DM6L-v2.3` `after_global2` Engram & Sorted Micro-MoE (`251.66 MB`)
- **M58-A (`after_global2` Dense `1024`, `14.13M` total / `~9.4M` active) — PROMOTED (`BReC-DM6L-v2` Champion):** Placing decoupled `VectorizedEngram` after `global_2` kept both `FG2-GDN2-Neg -> local_1` and `[GlobalKV]` untouched, sweeping every pillar over `v0.15.0`: **Code 2K `0.8196`** (`-0.0157`, beating 8L `11.44M` `0.8212`), **Code 8K `0.6925`** (`-0.0128`), **Edu 2K `1.4101`** (`-0.0132`), **Clean Algo ID `83.0%`** (`100% add`, `100% var_trace`, `49.3% mod_chain`), **Algo OOD `30.5%`** (`67.6% var_trace`), **all-time record Passkey `PK48` `2.45/2.57`**, `101,099 B/s` (`no_ckpt`, `1.95 GB` RAM), and `1,205 KB` 8K KV.
- **M58-B (`after_global2` + Sorted-Index Micro-MoE `384 + 6x192 top-2`, `16.50M` / `-25%` active FFN):** `sorted_indices=True` Metal fix accelerated training `31.8×` (`96.4K B/s`, `2.04 GB` RAM, `moe_aux=1.40`) and set all-time `251.66 MB` records on **Code 2K (`0.8195`)** and **Edu 2K (`1.4051`)** with `31.0%` OOD, but `B=1` decode hit `735 tok/s` due to `gather_mm` launch latency at small `d=384` (`PK48 2.56/2.95`, `Algo ID 79.5%`). Reserved for `50M+` scaling.

## Milestone 59 — Flagship `BReC-DM6L-v2-18M` Scale-Up (`503.32 MB`)
- **Historic OOD Breakthrough (`40_brec_dm6l_v2_18m_500m`, `25.39M` total / `~19.1M` active, `no_ckpt`):** Achieved the **first `100.0%` (`71/71`) zero-shot OOD `var_trace`** in project history (`Algo OOD = 43.0%` vs `18M-v1`'s `20.0%`), while beating `18M-v1` across every pillar: **Code 2K `0.7241`** (`-0.0064`), **Code 8K `0.6138`** (`-0.0034`), **Edu 2K `1.3120`** (`-0.0100`), **Zero-Leak 500M Algo ID `84.5%`** (`mod_chain 53.7%`, `add 100%`, `vt 100%`), **`+15.6%` faster training** (`74,698 B/s`, `112.3m` vs `129.8m`), `2.58 GB` RAM, `2,383 KB` 8K KV (`6.07×` smaller than `B0-Standard-18M`), and `0.00000` reload parity.

## Milestone 60 — `BReC-DM6L-v2.4` Zero-KV Polish (`251.66 MB`)
- **M60-B (Iso-Param Dual-Depth Engram `g2+g4`, `14.13M`) — PROMOTED:** Splitting the exact same Engram parameter budget across `after_global2` and `after_global4` set an **all-time `251.66 MB` Code 8K record (`0.6890`, beating 8L `0.6898`, `-0.1537` delta)**, restored Global-NoPE sharpness (`SSMax 0.242 -> 0.256`), jumped **Algo OOD `30.5% -> 38.5%` (`var_trace 67.6% -> 88.7%`)**, held `83.0%` Clean Algo ID (`100% add`, `100% vt`, `49.3% mod`), `0.8194` Code 2K, `2.42/2.67` PK48, and `904 tok/s` 8K decode (`1,208 KB` KV).
- **M60-A (`FG2` QKV ShortConv-k4, `14.13M`) — REJECTED:** Improved Code 2K (`0.8176`) and PK48 (`2.24/2.56`), but 4-token QKV smearing inside `FG2-GDN2-Neg` degraded single-token associative state tracking (`Algo ID 83.0% -> 79.0%`, `Algo OOD 30.5% -> 16.0%`, `var_trace OOD 22.5%`). Keep `FG2-GDN2-Neg` 1-token sharp.

## Milestone 61 — Flagship `BReC-DM6L-v2-50M` (`1,500 MB`, `CharHead-16k`)
- **All-Time Compression & ID Reasoning Records (`43_brec_dm6l_v2_50m_1500m`, `61.02M` total / `51.59M` active, `9.88 hrs`, `4.24 GB` RAM, `0.00000` parity):** Beat `50M-v1` (`v0.16.0`) across every compression and long-context metric: **Code 2K `0.6081`** (`-0.0066`), **Code 8K `0.4763`** (`-0.0062`), **Code 16K `0.4522`** (`-0.0075`), **Edu 2K `1.1732`** (`-0.0069`), **Zero-Leak `1500M` Algo ID `99.5%`** (`199/200`: `mod_chain 100%`, `add 100%`, `var_trace 98.5%`), `SSMax = 0.277`, `ca = 0.733`, and `2,242 KB` 8K KV (`+9 KB` over `v1`, `6.45×` smaller than 18M dense `B0`).
- **OOD Caveat Flagged for Audit:** Zero-shot `Algo OOD` scored `13.5%` (`var_trace 19.7%`, mirroring `50M-v1`'s drop to `16.0%` / `24%` on `mix_1500mb` `mc16k_v1` vs `18M-v2`'s `100.0%` on `mc8k_v3`). Under forensic audit prior to Milestone 62 public benchmarks & SFT v5.

## Milestone 62 — `BReC-DM6L-v2` External Public Benchmarks & `SFT v5` (`32 KB` Instruct)
- **Public Zero-Shot Benchmarks (`50M-v2` Base vs `50M-v1` Base @ `~0.51B` tokens):** WikiText-103 **`1.4397`** (`-0.0271`), ARC-Easy ByteNorm **`37.0%`** (`+1.3%`), HellaSwag-1k **`31.6% / 34.7%`** (`+0.4%`), PIQA-1k **`58.1%`** (`+1.6%`), WinoGrande **`49.8%`**, LAMBADA-1k `11.7%`, SciQ `68.3%`.
- **Landmark `1K -> 32K` (`16×` Context) `SFT v5` (`44_brec_dm6l_v2_50m_sftv5`, `0.00000` parity):** Restored **100.0% / 100.0% / 100.0% / 100.0% / 100.0%** Hard Mid-Doc Distractor Needle (`1K/4K/8K/16K/32K`, vs `SFT v4` `6.2%` at `32K`), **100% / 100% / 100% / 93.8% / 81.2%** unseen Natural Doc Q&A (`1K->32K`, vs `v4` `25.0%` at `32K`), and **100% / 100% / 100%** Passkey48 (`1K/4K/8K`), while halving SFT drift (`Code 2K = 0.6369`, `Code 16K = 0.4750`, `Edu 2K = 1.1999`, `0-Leak 1500M Algo ID = 99.0%`, WikiText-103 `1.4674`, HellaSwag `32.0%`, PIQA `59.0%`).

## Milestone 63 — Standalone PyTorch `v2` Port, Parity Verification & Hugging Face Release
- **Standalone PyTorch `v2` Port (`export/brec_dm6l_v2_torch.py`, `60,426,449` inference params):** 5/5 parity tests passed vs MLX (`max_abs_diff = 5.34e-5` FP32 forward, `mean_abs_diff = 6.87e-6`, `4.77e-5` static KV/GDN2-Neg/Dual-Engram engine, exact `16/16` greedy token parity on `116.3 MB` BF16 safetensors).
- **Published (`v1` Preserved):** Uploaded `Midnightshark/BReC-DM6L-v2-50M` and `Midnightshark/BReC-DM6L-v2-50M-Instruct` (`SFT v5`, 100% 32 KB Distractor Needle), added `export/app_v2.py` + `export/BReC_DM6L_v2_50M_Demo.ipynb`, updated `README.md`, and pushed `main` + `v0.18.0-dm6l-v2-50m` to GitHub.

## Milestones 64–68 — BReC-Bridge v3, Function-Preserving Engram-Grow (61M -> 91M), and Active On-Policy Transfer (`v0.19.0`)
- **Cross-Tokenizer Bridge (`brec/brec_bridge.py`):** Exact UTF-8 byte-boundary alignment (`99.81%` prefix map coverage from `Qwen3-4B-4bit` 151k BPE -> `MorphChar-16k`, `79.2%–82.4%` sync density) combining `tau=1.0` confidence-gated support-restricted conditional `PrefixBridge-KL` (zero tail gradient) + penultimate `h_g4` `Span-RepKD` (training-only projector discarded at save time; 100% pure `BReC-DM6L-v2`).
- **M65A (Zero-Inertia From-Scratch Proof, `9M-v2`, `1.27M` tok):** `BReC-Bridge v3` swept 4-for-4 over Pure CE (`Code 2K: 2.2778 -> 2.2604`, `Code 8K: 2.3244 -> 2.2846`, `Edu 2K: 2.0469 -> 2.0442`, `WT-103: 2.5928 -> 2.5853`) and eliminated Epoch-3 code overfitting (`-0.0489` BPB).
- **M66A (`brec/engram_grow.py`):** Function-preserving expansion of Dual-Depth `VectorizedEngram` (`24 -> 96` dim/head, `61.02M -> 91.06M`) verified at **`step0_max_abs_diff = 0.0`**, **`0.00 KB` extra KV cache** (`2242.02 KB`), and **`812.3 tok/s`** cold 8K static decode.
- **M67–M68 (Active On-Policy Synthesis + 3,000-Window Joint Bridge, `91.06M`):** On-policy `Qwen3-4B` synthesis lifted Top-24 recall to **`94.95%`** (`Top-1 = 67.14%`). `m68_joint_grow_bridge` beat `base_v018` across every external benchmark (`WT-103: 1.4397 -> 1.4203`, `LAMBADA: 11.7% -> 14.1%`, `ARC-E: 37.8% -> 38.4%`, `SciQ: 68.3% -> 69.0%`, `HS-1k BN: 34.7% -> 35.6%`, `PIQA: 58.1% -> 58.9%`, `5-QA BN: 49.58% -> 50.04%`) while holding **`Algo ID = 99.5%`** and beating 1:1 `m68_joint_grow_ce` (`1.4214`, `13.8%`, `49.99%`).

## Milestone 69 — Scaled 6,949-Window Clean-Prose Joint BReC-Bridge v3 on 91.06M Engram-Grow (`v0.20.0`)
- **Disjoint Cache (`data/m69_scaled_bridge`):** Synthesized `7,200` plain-prose on-policy `Qwen3-4B-4bit` lessons + `1,200` raw unseen windows from shards `-2` (`3,949` new windows, `sync=83.01%`, `Top-24=92.48%`); unified pool = `6,949` windows (`1,737` steps @ 1 epoch, `50/50` replay, `core:0.20x / oldEng:3.0x / newEng:16.0x`).
- **7-for-7 Sweep over 1:1 Pure-CE Control (`m69_scaled_grow_bridge` vs `m69_scaled_grow_ce`):** `WT-103 = 1.4189` (vs `1.4195`, `-0.0208` vs `base_v018`), `LAMBADA = 13.0%` (vs `12.9%`), `ARC-E BN = 37.46%` (vs `36.99%`), `SciQ = 69.1%` (vs `68.7%`), `WinoGrande = 50.99%` (vs `50.67%`), `HS-1k BN = 35.0%` (vs `34.9%`), `PIQA = 59.0%` (vs `58.9%`), **`5-QA BN Avg = 50.31%`** (vs `50.03%`, `+0.73%` vs base), **`Algo ID = 99.5%`**.
- **Efficiency:** Fresh `+30M` Engram columns woke up to `45.9%` (`g2`) / `46.3%` (`g4`); cold 8K static decode = **`818.5 tok/s`** at **`2,242.02 KB`** KV cache (`0.00 KB` overhead).
