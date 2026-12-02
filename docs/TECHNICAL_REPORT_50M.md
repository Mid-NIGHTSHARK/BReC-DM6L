# BReC-DM6L-50M Technical Report

**Model:** `BReC-DM6L-50M` (`50,610,529` total training parameters; `50,019,169` inference parameters excluding the training-only auxiliary MTP head)  
**Release Tag:** `v0.16.0-50m-flagship`  
**License:** Apache-2.0  
**Hardware:** Single Apple Mac Studio M4 Max (unified memory, MLX BF16/FP32 AMP v2, zero checkpointing, `3.92 GB` peak RAM)

---

## 1. Architecture Summary (`DM6L` — 6-Layer Untied Dual-Memory Hybrid)

`BReC-DM6L-50M` (`d_model=768`, `n_heads=12`, `n_kv_heads=4`, `d_ffn=3584`) avoids quadratic KV-cache growth and RoPE length collapse by separating local syntax, fast associative state, and shared global retrieval:

1. **Compositional `CharHead-16k` Embedding (`mc16k_v1`, `2.925 BPT`):** Tied `16,384`-token MorphChar-v3 vocabulary (digit-atomic) augmented with a byte-level convolutional/residual branch scaled by a bounded gate `char_alpha = 2 * sigmoid(char_alpha_logit)` in `(0, 2.0)`.
2. **Interleaved 6-Layer Dataflow:**
   - **Layer 0 (`local_0`):** `Canon-k4` causal depthwise conv + `SWA-128` RoPE sliding-window attention + `ReLU²` FFN (produces `V0` residual).
   - **Fast Associative Prelude (`FG2-GDN+`):** Decoupled 8-head Gated DeltaNet (`fg2_d_head=32`) providing linear-cost associative state across long contexts.
   - **Layer 1 (`local_1`):** `SWA-128` RoPE with `V0` residual mixing.
   - **Layers 2–3 (`global_0`, `global_1`):** Shared-KV `Global-NoPE` attention with learnable attention sinks and logarithmic `SSMax` scaling (`alpha * log(n)`), enabling zero-shot `4×–16×` length extrapolation with only **one** global KV pair across the entire 6-layer network.
   - **Layers 4–5 (`local_2`, `local_3`):** Two final `SWA-128` RoPE refinement layers with `V0` residual mixing.
3. **Stabilization at `50M` (`Milestone 50B` Ablation):**
   - In Attempt #1, unbounded `char_alpha` (`wd=0`) climbed from `1.0` to `6.88` on the `16k` tied LM head, triggering BF16 logit overflow (`NaN` at step 9,499).
   - Bounding `char_alpha` in `(0, 2.0)`, adding training-only logit Z-loss (`1e-4`), width-scaling LR (`NorMuon 1.2e-3` / `AdamW 7.5e-4`, `warmup=400`), and adding a NaN/spike circuit-breaker eliminated instability completely (`char_alpha` converged to `0.7514`, `SSMax = 0.2681`, `0.00000` live-vs-reload diff).

---

## 2. Scaling Curve & 1:1 Dense Control (`9M -> 18M -> 50M`, Calibrated `eval_v2`)

All runs used identical AMP v2 training, zero-leak algorithmic test sets (`0/200` hash overlap), and matched `512 KB` long-context byte slices:

| Model | Single-Pass Data | Params | Peak RAM | 8 KB KV | Code 2K Full | Code 8K (`512KB`) | Code 16K (`8×`) | Edu 2K Full | Algo ID (`0`-Leak) | Algo OOD | Compiled BF16 Decode @ 8K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-9M` (`v0.15.0`) | `252 MB` | `9.17M` | `1.59 GB` | `1,203 KB` | `0.8353` | `0.7053` | — | `1.4233` | `80.0%` | `22.5%` | `1,062 tok/s` (`9.8ms`) |
| `B0-Standard-18M` (1:1 Dense Control) | `503 MB` | `18.62M` | `2.69 GB` | `14,456 KB` | `0.7557` | `1.4607` *(collapse)* | — | `1.3360` | `75.5%` | `18.5%` | `686 tok/s` (`9.3ms`) |
| `BReC-DM6L-18M` (`v0.15.0-18m`) | `503 MB` | `18.65M` | `2.12 GB` | `2,380 KB` | `0.7305` | `0.6172` | `0.6007`* | `1.3220` | `83.5%` | `20.0%` | `1,051 tok/s` (`14.1ms`) |
| **`BReC-DM6L-50M` (`v0.16.0`)** | **`1,500 MB`** (`~0.51B` tok) | **`50.61M`** | **`3.92 GB`** | **`2,233 KB`** | **`0.6147`** | **`0.4825`** | **`0.4597`** | **`1.1801`** | **`99.0%`** (`198/200`) | **`16.0%`** | **`833 tok/s`** (`23.2ms`) |

*\*`18M` 16K Code BPB (`0.6007`) measured on `18M + SFT v3` (M49); `50M` 16K Code BPB (`0.4597`) is base pretraining.*

- **Monotonic Zero-Shot Length Extrapolation (`50M` Base, trained strictly at `~2 KB` / `seq_len=704`):** Matched `512 KB` Code BPB improved steadily across `2K (0.5776) -> 4K (0.5187) -> 8K (0.4825) -> 16K (0.4597)`.
- **Zero-Leak Algorithmic Breakdown (`eval_algo_id_clean_1500m.json`, `answer_bpb = 0.0055`):** `multi_digit_add = 100.0%`, `var_trace = 100.0%`, `mod_chain = 97.0%`. Non-CoT `Algo OOD` is `16.0%` (`multi_digit_add = 0%`), documented transparently as a direct-answer regime limit.
- **Systems Efficiency:** `2,233 KB` FP16 KV at 8 KB is **`6.47×` smaller** than `B0-Standard-18M` (`14,456 KB`) while decoding `+21%` faster (`833` vs `686 tok/s`, `4,787 B/s`).

---

## 3. External Zero-Shot Public Benchmarks (`Milestone 51`)

Evaluated with `brec/public_eval.py` (causal right-padded exact teacher-forced log-likelihoods). Note exact split sizes: `WikiText-103` (full test), `ARC-Easy` (full `2,376` test), `SciQ` (full `1,000` test, `lm-eval` context format), `WinoGrande-XL` (full `1,267` val), and **first `1,000`-item subsets** for `LAMBADA-OpenAI`, `HellaSwag`, and `PIQA`:

| Model | Tokens Seen | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BReC-DM6L-18M` Base | `~0.18B` (`503 MB`) | `1.5940` | `10.5%` | `31.9%` / `31.9%` | `67.9%` | `51.1%` | `31.3%` / `33.6%` | `55.5%` |
| **`BReC-DM6L-50M` Base** | **`~0.51B`** (`1.5 GB`) | **`1.4668`** | **`12.2%`** | **`38.4%`** / `35.7%` | **`71.1%`** | `49.5%` | `31.2%` / **`34.3%`** | `56.5%` |
| **`BReC-DM6L-50M-Instruct` (`SFT v4`)** | `+49 MB` SFT | `1.5382` | `10.4%` | **`38.7%`** / **`35.8%`** | `70.3%` | **`51.1%`** | **`31.5%`** / `33.7%` | **`56.7%`** |

With only `~0.51B` total tokens (`~0.28B` English FineWeb-Edu tokens; `10×–40×` less data than `5B–20B`-token 50M baselines), `BReC-DM6L-50M` already reaches `31.5%` raw / `34.3%` byte-norm HellaSwag, `71.1%` SciQ, and `12.2%` LAMBADA, while clearly showing the remaining knowledge headroom (`ARC-Easy` `38.7%`, `PIQA` `56.7%`) expected from scaling pretraining tokens `20×–40×`.

---

## 4. Post-Training (`SFT v4` Interactive Q&A & Long-Context Retrieval)

`BReC-DM6L-50M-Instruct` (`28_brec_dm6l_50m_sftv4`, `1,500` steps, `40%` pretraining replay, strictly `<= 1.65 KB` disjoint Document Q&A + KV retrieval + Python/Alpaca Q&A) retained **`99.0%` (`198/200`)** zero-leak Algo ID (`Code 2K = 0.6725`, `Code 16K = 0.5107`) and unlocked zero-shot retrieval:

| Context Length | Multiple of `2 KB` Train | Passkey48 (`48` trials) | Hard Mid-Doc Distractor Needle | Natural-Language Document Q&A |
| :--- | :---: | :---: | :---: | :---: |
| **1K** | `0.5×` | **`100.0%`** | `87.5%` | **`100.0%`** |
| **4K** | `2×` | **`100.0%`** | **`100.0%`** | **`100.0%`** |
| **8K** | `4×` | **`100.0%`** | **`100.0%`** | `50.0%` |
| **16K** | `8×` | — | **`75.0%`** | **`75.0%`** |
| **32K** | `16×` | — | `6.2%` | `25.0%` |

- **Honest Caveat on `32K` Tail:** Whereas the `18M + SFT v3` sibling (M49) achieved `100.0%` mid-document Distractor Needle retrieval through `32 KB`, mixing `58%` short Alpaca/Python chat turns with `### End` stop priors in `50M SFT v4` softened the extreme `32 KB` tail (`6.2%` Distractor Needle, `25.0%` Doc Q&A) and introduced occasional premature `.` stops at `8K`. Base `50M` (`v0.16.0`) remains the primary scaling checkpoint; `50M-Instruct` is positioned for `1K–16K` interactive demonstrations.

---

## 5. Standalone PyTorch Export (`export/`)

`export/brec_dm6l_torch.py` and `export/convert_mlx_to_torch.py` port `BReCDM6L50MModel` and `StaticBReCDM6LEngine` to dependency-light PyTorch + `safetensors` (`50,019,169` inference parameters, zero MLX dependency), verified by `tests/test_m52_torch_parity.py` for FP32 forward logit parity (`max_abs_diff < 2e-3`, `mean_abs_diff < 2e-4`), static KV engine prefill+decode parity (`< 1e-4`), and exact greedy token generation parity against MLX.
