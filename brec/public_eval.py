"""
Milestone 51 — Zero-Shot Public Benchmark Suite (brec/public_eval.py):
Evaluates MLX BReC models cleanly on standard external Hugging Face Parquet benchmarks:
  1. WikiText-103 Test BPB (Salesforce/wikitext, wikitext-103-raw-v1, full test split)
  2. LAMBADA-OpenAI Zero-Shot Exact Match & Word BPB (EleutherAI/lambada_openai, n=1000)
  3. ARC-Easy Zero-Shot Multiple-Choice Acc & Byte-Norm Acc (allenai/ai2_arc, full 2,376 test)
  4. SciQ Zero-Shot Acc & Byte-Norm Acc (allenai/sciq, full 1,000 test, lm-eval context format)
  5. WinoGrande-XL Zero-Shot Acc (allenai/winogrande, full 1,267 validation)
  6. HellaSwag Zero-Shot Acc & Byte-Norm Acc (Rowan/hellaswag, first 1,000 validation)
  7. PIQA Zero-Shot Acc & Byte-Norm Acc (baber/piqa -> ybisk/piqa graceful fallback, first 1,000 val)
Uses exact right-padded batched teacher-forced log-likelihoods (mathematically identical to B=1
for causal Dual-Memory layers and exact for greedy multi-token LAMBADA matching).
"""
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def score_continuations_batched(
    model,
    tokenizer: Tokenizer,
    pairs: List[Tuple[str, str]],
    batch_size: int = 32,
    max_seq_len: int = 512,
) -> List[Tuple[float, float, int]]:
    """
    For each (prompt, continuation), computes:
      (sum_logprob_nats, byte_norm_logprob_nats_per_byte, n_scored_tokens)
    using exact common-prefix boundary handling and causal right-padded batching.
    """
    prepared: List[Tuple[List[int], int, int]] = []
    for prompt, cont in pairs:
        p_ids = tokenizer.encode(prompt).ids
        full_ids = tokenizer.encode(prompt + cont).ids
        # Find exact common prefix length (handles any boundary BPE merge safely)
        k = 0
        lim = min(len(p_ids), len(full_ids))
        while k < lim and p_ids[k] == full_ids[k]:
            k += 1
        if k == 0 and len(full_ids) > 1:
            k = 1
        if k >= len(full_ids):
            # Fallback if continuation tokenized to empty
            cont_ids = tokenizer.encode(cont).ids
            full_ids = list(p_ids) + list(cont_ids)
            k = len(p_ids)
        if len(full_ids) > max_seq_len:
            trim = len(full_ids) - max_seq_len
            full_ids = full_ids[trim:]
            k = max(1, k - trim)
        n_bytes = max(1, len(cont.encode("utf-8")))
        prepared.append((full_ids, k, n_bytes))

    # Sort by length for minimal right-padding overhead, then unsort back
    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i][0]))
    results: List[Tuple[float, float, int]] = [(0.0, 0.0, 0)] * len(prepared)

    for off in range(0, len(order), batch_size):
        idxs = order[off : off + batch_size]
        max_l = max(len(prepared[i][0]) for i in idxs)
        if max_l < 2:
            continue
        arr = np.zeros((len(idxs), max_l), dtype=np.int32)
        for bi, orig_i in enumerate(idxs):
            seq = prepared[orig_i][0]
            arr[bi, : len(seq)] = seq

        x = mx.array(arr, dtype=mx.int32)
        logits = model(x, use_checkpoint=False)[:, :-1, :]  # (B, L-1, V)
        targets = x[:, 1:]  # (B, L-1)
        nll = nn.losses.cross_entropy(logits, targets, reduction="none").astype(mx.float32)
        mx.eval(nll)
        nll_np = np.array(nll)

        for bi, orig_i in enumerate(idxs):
            seq, k, n_bytes = prepared[orig_i]
            end = len(seq)
            if k < end:
                # Token at index t is predicted by position t-1 in nll_np
                tok_nll = float(np.sum(nll_np[bi, k - 1 : end - 1]))
                sum_lp = -tok_nll
                results[orig_i] = (sum_lp, sum_lp / float(n_bytes), end - k)
            else:
                results[orig_i] = (-1e9, -1e9, 0)

    return results


def eval_wikitext103_bpb(model, tokenizer: Tokenizer, lens_mx: mx.array, seq_len: int, batch_size: int = 8) -> Dict[str, Any]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n".join(ds["text"])
    ids = np.asarray(tokenizer.encode(text).ids, dtype=np.int32)
    n_seq = len(ids) // seq_len
    arr = ids[: n_seq * seq_len].reshape(n_seq, seq_len)

    nll_tot = 0.0
    bytes_tot = 0.0
    toks_tot = 0
    for i in range(0, n_seq, batch_size):
        xb = mx.array(arr[i : i + batch_size], dtype=mx.int32)
        _, bpb_b, nb_b = model.compute_loss(xb, lens_mx, include_mtp=False, use_checkpoint=False)
        mx.eval(bpb_b, nb_b)
        nb = float(nb_b.item())
        nll_tot += float(bpb_b.item()) * nb * math.log(2.0)
        bytes_tot += nb
        toks_tot += xb.shape[0] * (seq_len - 1)

    bpb = nll_tot / max(1.0, bytes_tot * math.log(2.0))
    # Approximate word-level perplexity (standard ~5.35 bytes/word on WT-103)
    n_words = max(1, len(text.split()))
    word_ppl = math.exp(min(20.0, nll_tot / float(n_words)))
    return {
        "bpb": round(bpb, 4),
        "word_ppl_approx": round(word_ppl, 2),
        "bytes_eval": int(bytes_tot),
        "tokens_eval": int(toks_tot),
    }


def eval_lambada_openai(model, tokenizer: Tokenizer, max_items: int = 1000, batch_size: int = 16) -> Dict[str, Any]:
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)

    prepared: List[Tuple[List[int], int, int]] = []
    for i in range(n):
        txt = ds[i]["text"].strip()
        if " " not in txt:
            continue
        prefix, last_w = txt.rsplit(" ", 1)
        cont = " " + last_w
        p_ids = tokenizer.encode(prefix).ids
        full_ids = tokenizer.encode(prefix + cont).ids
        k = 0
        lim = min(len(p_ids), len(full_ids))
        while k < lim and p_ids[k] == full_ids[k]:
            k += 1
        if k == 0 or k >= len(full_ids):
            continue
        if len(full_ids) > 512:
            trim = len(full_ids) - 512
            full_ids = full_ids[trim:]
            k = max(1, k - trim)
        prepared.append((full_ids, k, max(1, len(cont.encode("utf-8")))))

    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i][0]))
    exact = 0
    nll_tot = 0.0
    bytes_tot = 0.0

    for off in range(0, len(order), batch_size):
        idxs = order[off : off + batch_size]
        max_l = max(len(prepared[i][0]) for i in idxs)
        arr = np.zeros((len(idxs), max_l), dtype=np.int32)
        for bi, orig_i in enumerate(idxs):
            seq = prepared[orig_i][0]
            arr[bi, : len(seq)] = seq

        x = mx.array(arr, dtype=mx.int32)
        logits = model(x, use_checkpoint=False)[:, :-1, :]
        targets = x[:, 1:]
        preds = mx.argmax(logits, axis=-1)
        nll = nn.losses.cross_entropy(logits, targets, reduction="none").astype(mx.float32)
        mx.eval(preds, nll)
        preds_np = np.array(preds)
        targs_np = np.array(targets)
        nll_np = np.array(nll)

        for bi, orig_i in enumerate(idxs):
            seq, k, n_bytes = prepared[orig_i]
            end = len(seq)
            # Greedy multi-token exact match <=> every target token equals teacher-forced argmax
            if np.array_equal(preds_np[bi, k - 1 : end - 1], targs_np[bi, k - 1 : end - 1]):
                exact += 1
            nll_tot += float(np.sum(nll_np[bi, k - 1 : end - 1]))
            bytes_tot += float(n_bytes)

    total = max(1, len(prepared))
    word_bpb = nll_tot / max(1.0, bytes_tot * math.log(2.0))
    return {
        "exact_match_pct": round(100.0 * exact / total, 2),
        "word_bpb": round(word_bpb, 4),
        "n_items": total,
    }


def _eval_mc_items(
    model,
    tokenizer: Tokenizer,
    items: List[Tuple[List[Tuple[str, str]], int]],
    batch_size: int = 32,
) -> Dict[str, Any]:
    flat_pairs: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int, int]] = []
    for choices, gold in items:
        s = len(flat_pairs)
        flat_pairs.extend(choices)
        spans.append((s, len(flat_pairs), gold))

    scores = score_continuations_batched(model, tokenizer, flat_pairs, batch_size=batch_size, max_seq_len=512)
    ok_raw = 0
    ok_norm = 0
    for s, e, gold in spans:
        sub = scores[s:e]
        pred_raw = max(range(len(sub)), key=lambda j: sub[j][0])
        pred_norm = max(range(len(sub)), key=lambda j: sub[j][1])
        if pred_raw == gold:
            ok_raw += 1
        if pred_norm == gold:
            ok_norm += 1
    n = max(1, len(spans))
    return {
        "acc_pct": round(100.0 * ok_raw / n, 2),
        "acc_norm_pct": round(100.0 * ok_norm / n, 2),
        "n_items": n,
    }


def eval_arc_easy(model, tokenizer: Tokenizer, max_items: int = 0) -> Dict[str, Any]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        prompt = f"Question: {row['question'].strip()}\nAnswer:"
        choices = [(prompt, " " + t.strip()) for t in texts]
        items.append((choices, gold))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_sciq(model, tokenizer: Tokenizer, max_items: int = 0) -> Dict[str, Any]:
    ds = load_dataset("allenai/sciq", split="test")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        sup = row.get("support", "").strip()
        q = row["question"].strip()
        prompt = f"{sup}\nQuestion: {q}\nAnswer:" if sup else f"Question: {q}\nAnswer:"
        opts = [row["distractor1"], row["distractor2"], row["distractor3"], row["correct_answer"]]
        choices = [(prompt, " " + o.strip()) for o in opts]
        items.append((choices, 3))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_winogrande(model, tokenizer: Tokenizer, max_items: int = 0) -> Dict[str, Any]:
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        sent = row["sentence"]
        if "_" not in sent:
            continue
        pre, post = sent.split("_", 1)
        pre = pre.rstrip()
        gold = 0 if str(row["answer"]).strip() == "1" else 1
        c1 = (f"{pre} {row['option1']}".strip(), post)
        c2 = (f"{pre} {row['option2']}".strip(), post)
        items.append(([c1, c2], gold))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_hellaswag(model, tokenizer: Tokenizer, max_items: int = 1000) -> Dict[str, Any]:
    ds = load_dataset("Rowan/hellaswag", split="validation")
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        if row["label"] == "":
            continue
        ctx = row["ctx"].strip()
        choices = [(ctx, " " + e.strip()) for e in row["endings"]]
        items.append((choices, int(row["label"])))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def eval_piqa_safe(model, tokenizer: Tokenizer, max_items: int = 1000) -> Dict[str, Any]:
    ds = None
    for repo in ("baber/piqa", "lighteval/piqa", "ybisk/piqa"):
        try:
            ds = load_dataset(repo, split="validation")
            break
        except Exception:
            continue
    if ds is None:
        return {"skipped": True, "reason": "No Parquet PIQA mirror accessible"}
    n = min(max_items, len(ds)) if max_items > 0 else len(ds)
    items = []
    for i in range(n):
        row = ds[i]
        prompt = f"Question: {row['goal'].strip()}\nAnswer:"
        choices = [(prompt, " " + row["sol1"].strip()), (prompt, " " + row["sol2"].strip())]
        items.append((choices, int(row["label"])))
    return _eval_mc_items(model, tokenizer, items, batch_size=32)


def run_public_benchmark_suite(
    model,
    tokenizer: Tokenizer,
    lens_mx: mx.array,
    seq_len: int,
    label: str = "model",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[{_ts()}] === PUBLIC ZERO-SHOT BENCHMARKS: {label} ===")
    res: Dict[str, Any] = {"label": label}

    res["wikitext103"] = eval_wikitext103_bpb(model, tokenizer, lens_mx, seq_len=seq_len, batch_size=8)
    print(f"  [WikiText-103] BPB={res['wikitext103']['bpb']:.4f} | approx_word_ppl={res['wikitext103']['word_ppl_approx']:.2f}")

    res["lambada_openai"] = eval_lambada_openai(model, tokenizer, max_items=1000, batch_size=16)
    print(f"  [LAMBADA-1000] EM={res['lambada_openai']['exact_match_pct']:.2f}% | word_bpb={res['lambada_openai']['word_bpb']:.4f}")

    res["arc_easy"] = eval_arc_easy(model, tokenizer, max_items=0)
    print(f"  [ARC-Easy    ] Acc={res['arc_easy']['acc_pct']:.2f}% | ByteNorm={res['arc_easy']['acc_norm_pct']:.2f}% (n={res['arc_easy']['n_items']})")

    res["sciq"] = eval_sciq(model, tokenizer, max_items=0)
    print(f"  [SciQ (ctx)  ] Acc={res['sciq']['acc_pct']:.2f}% | ByteNorm={res['sciq']['acc_norm_pct']:.2f}% (n={res['sciq']['n_items']})")

    res["winogrande"] = eval_winogrande(model, tokenizer, max_items=0)
    print(f"  [WinoGrande  ] Acc={res['winogrande']['acc_pct']:.2f}% (n={res['winogrande']['n_items']})")

    res["hellaswag"] = eval_hellaswag(model, tokenizer, max_items=1000)
    print(f"  [HellaSwag-1k] Acc={res['hellaswag']['acc_pct']:.2f}% | ByteNorm={res['hellaswag']['acc_norm_pct']:.2f}%")

    res["piqa"] = eval_piqa_safe(model, tokenizer, max_items=1000)
    if not res["piqa"].get("skipped"):
        print(f"  [PIQA-1k     ] Acc={res['piqa']['acc_pct']:.2f}% | ByteNorm={res['piqa']['acc_norm_pct']:.2f}%")
    else:
        print(f"  [PIQA        ] Skipped ({res['piqa']['reason']})")

    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    print(f"  [{_ts()}] Public suite finished for {label} in {res['elapsed_sec']:.1f}s")
    return res
