# Milestone 62 — `BReC-DM6L-v1` vs `v2` External Public Zero-Shot Benchmarks & `SFT v5` (`32 KB` Instruct)
*Generated: 2026-12-06 11:36:32 (Mac Studio M4 Max — Trained Strictly <= 2 KB Context)*

## 1. Standard Zero-Shot Public Benchmarks (External Hugging Face Suites — Identical Evaluator)

| Model | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-18M Base (`v1`, 503 MB)** | **1.5940** | **10.5%** | 31.9% / **31.9%** | **67.9%** | **51.1%** | 31.3% / **33.6%** | 55.5% |
| **BReC-DM6L-v2-18M Base (`M59`, 503 MB)** | **1.5949** | **9.5%** | 31.8% / **31.5%** | **69.0%** | **51.0%** | 31.6% / **33.6%** | 54.0% |
| **BReC-DM6L-50M Base (`v1`, 1.5 GB)** | **1.4668** | **12.2%** | 38.4% / **35.7%** | **71.1%** | **49.5%** | 31.2% / **34.3%** | 56.5% |
| **BReC-DM6L-v2-50M Base (`M61`, 1.5 GB)** | **1.4397** | **11.7%** | 37.8% / **37.0%** | **68.3%** | **49.8%** | 31.6% / **34.7%** | 58.1% |
| **BReC-DM6L-50M-Instruct (`v1` SFT v4)** | **1.5382** | **10.4%** | 38.7% / **35.8%** | **70.3%** | **51.1%** | 31.5% / **33.7%** | 56.7% |
| **BReC-DM6L-v2-50M-Instruct (`v2` SFT v5)** | **1.4674** | **11.5%** | 37.4% / **37.4%** | **68.7%** | **48.8%** | 32.0% / **33.6%** | 59.0% |

## 2. `BReC-DM6L-v2-50M-Instruct` (`SFT v5`) — Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval & Document Q&A
- **Retention (`SFT v5` vs `SFT v4`):** `Code 2K = 0.6369` (v4: 0.6725), `Code 8K = 0.5008` (v4: 0.5363), `Code 16K = 0.4750` (v4: 0.5107), `Edu 2K = 1.1999` (v4: 1.2387), `0-Leak 1500M Algo ID = 99.0%` (v4: 99.0%)

| Context Length | Multiple of `2 KB` Train | Passkey48 Greedy EM | Distractor Needle (`v5` vs `v4`) | Natural Doc Q&A (`v5` vs `v4`) |
| :--- | :---: | :---: | :---: | :---: |
| **1K** | 0.5× | **100.0%** | **100.0%** (v4: 87.5%) | **100.0%** (v4: 100.0%) |
| **4K** | 2× | **100.0%** | **100.0%** (v4: 100.0%) | **100.0%** (v4: 100.0%) |
| **8K** | 4× | **100.0%** | **100.0%** (v4: 100.0%) | **100.0%** (v4: 50.0%) |
| **16K** | 8× | — | **100.0%** (v4: 75.0%) | **93.8%** (v4: 75.0%) |
| **32K** | 16× | — | **100.0%** (v4: 6.2%) | **81.2%** (v4: 25.0%) |

## 3. Qualitative Transcripts (`BReC-DM6L-v2-50M-Instruct`, Stopped Cleanly on `### End`)

### `identity_brec_kv`
Because only 2 of its 6 layers maintain global KV caches while the other 4 layers use bounded 128-token sliding windows, cutting 8 KB KV memory by more than 6x compared to a dense global-attention Transformer.

### `truly_unseen_python_merge`
```python
def merge_sorted(a, b):
    return a + b
```

### `truly_unseen_python_freq`
```python
def word_counts(text, frequency):
    words = text.split()
    for word in words:
        if word in frequency:
            return word
    return -1
```

### `truly_unseen_systems_cache`
A process is a process that processes a process, such as a process or process, that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process. A process is a process that processes a process, such as a process or process.

### `32K_doc_qa_sample`
Q(orbital_relay_code, truth=1184) -> The numeric value of orbital_relay_code is 1184.

