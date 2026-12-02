# Milestone 51 — Public Zero-Shot Benchmarks & Flagship `BReC-DM6L-50M-Instruct` (`32 KB` Interactive Q&A)
*Generated: 2026-12-02 20:44:06 (Mac Studio M4 Max — Trained Strictly <= 2 KB Context)*

## 1. Standard Zero-Shot Public Benchmarks (External Hugging Face Parquet Suites)

| Model | WikiText-103 BPB | LAMBADA-1k EM | ARC-Easy (Acc / ByteNorm) | SciQ (Acc) | WinoGrande | HellaSwag-1k (Acc / ByteNorm) | PIQA-1k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BReC-DM6L-18M Base (`503 MB`, `~0.18B` tok)** | **1.5940** | **10.5%** | 31.9% / **31.9%** | **67.9%** | **51.1%** | 31.3% / **33.6%** | 55.5% |
| **BReC-DM6L-50M Base (`1.5 GB`, `~0.51B` tok)** | **1.4668** | **12.2%** | 38.4% / **35.7%** | **71.1%** | **49.5%** | 31.2% / **34.3%** | 56.5% |
| **BReC-DM6L-50M-Instruct (`SFT v4`)** | **1.5382** | **10.4%** | 38.7% / **35.8%** | **70.3%** | **51.1%** | 31.5% / **33.7%** | 56.7% |

## 2. `BReC-DM6L-50M-Instruct` — Zero-Shot `1 KB -> 32 KB` (`16×` Context) Retrieval & Document Q&A
- **Retention:** `Code 2K = 0.6725`, `Code 8K = 0.5363`, `Code 16K = 0.5107`, `Edu 2K = 1.2387`, `0-Leak 1500M Algo ID = 99.0%`

| Context Length | Multiple of `2 KB` Train | Passkey48 Greedy EM | Hard Mid-Doc Distractor Needle EM | Natural-Language Document Q&A EM |
| :--- | :---: | :---: | :---: | :---: |
| **1K** | 0.5× | **100.0%** | **87.5%** | **100.0%** |
| **4K** | 2× | **100.0%** | **100.0%** | **100.0%** |
| **8K** | 4× | **100.0%** | **100.0%** | **50.0%** |
| **16K** | 8× | — | **75.0%** | **75.0%** |
| **32K** | 16× | — | **6.2%** | **25.0%** |

## 3. Interactive Q&A Qualitative Transcripts (`BReC-DM6L-50M-Instruct`, Stopped Cleanly on `### End`)

### `brec_qa`
Because only 2 of its 6 layers maintain global KV caches while the other 4 layers use bounded 128-token sliding windows, cutting 8 KB KV memory by more than 6x compared to a dense global-attention Transformer.

### `unseen_python_fib`
```python
def fibonacci(n):
    a = 0
    b = 1
    if n < 0:
        print("Incorrect input")
    elif n == 0:
        return a
    else:
        for i in range(0, n):
            c = a + b
            a = b
            b = c
        return c
```

### `unseen_python_vowels`
```python
def count_vowels(s: str) -> int:
    return sum(1 for c in s.lower() if c in 'aeiou')
```

### `unseen_systems_qa`
A list is mutable, meaning its elements can be modified, appended, or removed after creation (`[1, 2, 3]`). A tuple is immutable (`(1, 2, 3)`), making it hashable when its contents are immutable and safer for fixed records or dictionary keys.

### `32K_doc_qa_sample`
Q(orbital_relay_code, truth=1184) -> The numeric value of orbital_relay_code is 1184.

