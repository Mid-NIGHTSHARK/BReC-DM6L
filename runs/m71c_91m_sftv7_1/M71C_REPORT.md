# Milestone 71C — Format-Generalizing `SFT v7.1` (8-Format Retrieval + Pointer Scratchpad + `30/70` Replay)

- **Training:** `20.22 min` | Peak RAM `5.65 GB` | Parity diff `0.00004`
- **Organic `ssmax_s` Trajectory:** `[{"step": 0, "g2": 0.193, "g4": 0.36}, {"step": 1, "g2": 0.193, "g4": 0.36}, {"step": 350, "g2": 0.203, "g4": 0.393}, {"step": 700, "g2": 0.208, "g4": 0.389}, {"step": 1050, "g2": 0.208, "g4": 0.388}, {"step": 1400, "g2": 0.21, "g4": 0.39}]`
- **Cold 8K Static Decode (`SFT v7.1`):** `{"tok_per_sec": 819.1, "kv_fp16_kb": 2242.02, "prefill_ms": 26.72}`

## 1. Retention, Targeted Public Suite, and Untargeted Benchmarks (`ARC-C`, `OBQA`, `BoolQ`)

| Model | Code 2K | Code 16K | Edu 2K | Algo ID | WT-103 | LAMBADA | 5-QA BN | ARC-C (BN) | OBQA (BN) | BoolQ-1k | **Untargeted 3-Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 61M SFT v5 | `0.6374` | `0.4180` | `1.1997` | `99.0%` | `1.4674` | `11.5%` | `49.50%` | `22.1%` | `27.2%` | `45.7%` | **`31.67%`** |
| 91M Base (M69) | `0.6124` | `0.3994` | `1.1772` | `99.5%` | `1.4189` | `13.0%` | `50.31%` | `21.9%` | `27.2%` | `53.3%` | **`34.14%`** |
| 91M SFT v6 | `0.6280` | `0.4116` | `1.1884` | `99.5%` | `1.4489` | `12.0%` | `49.83%` | `22.4%` | `27.0%` | `49.7%` | **`33.02%`** |
| 91M SFT v7 | `0.6365` | `0.4180` | `1.1979` | `99.5%` | `1.4615` | `11.4%` | `49.73%` | `21.6%` | `27.4%` | `53.2%` | **`34.06%`** |
| **91M SFT v7.1** | `0.6355` | `0.4182` | `1.1969` | `99.5%` | `1.4619` | `12.1%` | `50.36%` | `22.6%` | `27.0%` | `43.3%` | **`30.97%`** |

## 2. High-Power Held-Out Retrieval (`n=64` DocQA) & Zero-Shot Disjoint `RULER-lite`

| Model | Doc 8K (`n=64`) | Doc 16K (`n=64`, 95% CI) | Doc 32K (`n=64`, 95% CI) | DN 32K (`n=32`) | RULER MK-NIAH 4K / 8K / 16K / 32K | RULER VT-2Hop 4K / 8K / 16K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 61M SFT v5 | `100.0%` | `96.9%` (89.3-99.1) | `75.0%` (63.2-84.0) | `100.0%` | `3.1%` / `6.2%` / `6.2%` / `3.1%` | `6.2%` / `3.1%` / `3.1%` |
| 91M Base (M69) | `0.0%` | `0.0%` (0.0-5.7) | `0.0%` (0.0-5.7) | `3.1%` | `0.0%` / `0.0%` / `0.0%` / `0.0%` | `0.0%` / `0.0%` / `0.0%` |
| 91M SFT v6 | `98.4%` | `59.4%` (47.1-70.5) | `20.3%` (12.3-31.7) | `100.0%` | `0.0%` / `0.0%` / `0.0%` / `0.0%` | `0.0%` / `0.0%` / `0.0%` |
| 91M SFT v7 | `100.0%` | `98.4%` (91.7-99.7) | `92.2%` (83.0-96.6) | `100.0%` | `9.4%` / `3.1%` / `3.1%` / `3.1%` | `0.0%` / `0.0%` / `6.2%` |
| **91M SFT v7.1** | `100.0%` | `100.0%` (94.3-100.0) | `100.0%` (94.3-100.0) | `100.0%` | `53.1%` / `28.1%` / `37.5%` / `40.6%` | `9.4%` / `3.1%` / `28.1%` |

## 3. Unseen Qualitative Transcripts (`91M SFT v7.1`)

### `identity_brec_kv`
Because only 2 of its 6 layers maintain global KV caches while the other 4 layers use bounded 128-token sliding windows, cutting 8 KB KV memory by more than 6x compared to a dense global-attention Transformer.

### `truly_unseen_python_merge`
```python
def merge_sorted_list(a, b):
    merged_list = []
    for i in range(len(a)):
        if a[i] > b[i]:
            merged_list.append(a[i])
    return merged_list
```

### `truly_unseen_python_freq`
```python
def word_counts(text):
    words = text.split()
    return words

word_counts = word_counts(words)
print(word_counts)
```

### `unseen_systems_qa`
A list is mutable, meaning its elements can be modified, appended, or removed after creation (`[1, 2, 3]`). A tuple is immutable (`(1, 2, 3)`), making it hashable when its contents are immutable and safer for fixed records or dictionary keys.

### `32K_doc_qa_sample`
Q(grid_substation_key, truth=7461) -> The numeric value of grid_substation_key is 7461.

### `32K_ruler_mk_niah_sample`
Q(trident_pulse, truth=33038) -> The 5-digit code for trident_pulse is 33038.

### `16K_ruler_vt_2hop_sample`
Q(delta<-juliet<-gamma=9720) -> The numeric value of delta is 9720.

