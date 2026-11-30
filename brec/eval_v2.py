"""
Milestone 41 — Calibrated, Zero-Confounder Evaluation Suite (brec/eval_v2.py):
Fixes all five audit defects discovered in Milestones 1-40:
  1. Matched-Bytes Long-Context BPB: evaluates 2K / 4K / 8K on the EXACT SAME 512 KB
     (256x2K / 128x4K / 64x8K) slice alongside 100% full-shard 2K (eliminates 64 KB prefix bias).
  2. Calibrated Passkey Retrieval: 48 trials, leading-space prefix alignment verified,
     reports BOTH exact digit-only teacher-forced BPB AND true autoregressive greedy EM% + digit accuracy.
  3. Zero-Leak Algorithmic Reasoning: audits exact verbatim train.bin overlap in eval_algo_id.json,
     splits legacy score into leaked vs unseen, and builds/evaluates strictly disjoint eval_algo_id_clean.json.
  4. Unified Compiled Decode Benchmark: adds StaticDenseB0Engine (compiled sync-free Metal RoPE + static KV)
     so Dense B0 and BReC are benchmarked on the identical greedy loop (256 tokens, rep_penalty=1.0).
  5. Non-Bypassing LoopCDWrapperV2: overrides .generate() so LoopCD actually guides Algo ID/OOD decoding.
"""
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from brec.brec_v14 import BReCV14Model
from brec.eval import TASK_NAMES
from brec.morphchar import byte_level_token_to_bytes
from brec.pareto_m12 import DenseB0MuonRef
from brec.synthetic import gen_mod_chain, gen_multi_digit_add, gen_var_trace


def _strip_single_trailing_space(prompt: str) -> str:
    if prompt.endswith(" ") and (not prompt.endswith("  ")) and (not prompt.endswith("\n ")):
        return prompt[:-1]
    return prompt


# ==============================================================================
# 1. Compiled Sync-Free Static KV Engine for DenseB0MuonRef (Apples-to-Apples)
# ==============================================================================

def _apply_rope_pos(x: mx.array, pos_arr: mx.array, inv_freq: mx.array) -> mx.array:
    """Compile-safe non-traditional RoPE at traced scalar/1D position pos_arr."""
    angles = pos_arr.astype(mx.float32) * inv_freq
    cos = mx.cos(angles)[None, None, None, :]
    sin = mx.sin(angles)[None, None, None, :]
    xf = x.astype(mx.float32)
    half = x.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    y = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)
    return y.astype(x.dtype)


class StaticDenseB0Engine:
    """Compiled sync-free Metal static-KV decode engine for DenseB0MuonRef."""

    def __init__(self, model: DenseB0MuonRef, global_cap: int = 4096):
        self.model = model
        self.cfg = model.cfg
        self.cap = int(global_cap)
        self.e_eff = model.compute_effective_embeddings()
        mx.eval(self.e_eff)
        self.d_head = self.cfg.d_model // self.cfg.n_heads
        self.n_kv = self.cfg.n_kv_heads
        self.n_layers = len(model.layers)
        half = self.d_head // 2
        self._inv_freq = 1.0 / (float(self.cfg.rope_theta) ** (mx.arange(0, half, dtype=mx.float32) * (2.0 / self.d_head)))
        self._g_idx = mx.arange(self.cap, dtype=mx.int32)
        self._compile_kernel()

    def _compile_kernel(self):
        m = self.model
        e_eff = self.e_eff
        g_idx = self._g_idx
        inv_freq = self._inv_freq
        n_h = self.cfg.n_heads
        n_kv = self.n_kv
        dh = self.d_head
        D = self.cfg.d_model

        def step_fn(tok_id, pos_arr, k_stack, v_stack):
            x = e_eff[tok_id]
            zero = mx.array(0.0, dtype=x.dtype)
            neg = mx.array(-1e9, dtype=x.dtype)
            attn_mask = mx.where(g_idx <= pos_arr, zero, neg)[None, None, None, :]
            is_pos = (g_idx == pos_arr)[None, None, :, None]

            new_ks, new_vs = [], []
            for i, layer in enumerate(m.layers):
                h = layer.norm1(x)
                q = layer.q_proj(h).reshape(1, 1, n_h, dh).transpose(0, 2, 1, 3)
                k = layer.k_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
                v = layer.v_proj(h).reshape(1, 1, n_kv, dh).transpose(0, 2, 1, 3)
                q = _apply_rope_pos(q, pos_arr, inv_freq)
                k = _apply_rope_pos(k, pos_arr, inv_freq)

                ki = mx.where(is_pos, k, k_stack[i])
                vi = mx.where(is_pos, v, v_stack[i])
                out = mx.fast.scaled_dot_product_attention(q, ki, vi, scale=layer.scale, mask=attn_mask)
                out = out.transpose(0, 2, 1, 3).reshape(1, 1, D)
                x = x + layer.o_proj(out)
                x = x + layer.ffn(layer.norm2(x))
                new_ks.append(ki)
                new_vs.append(vi)

            logits = (m.core_norm(x) @ e_eff.T)[0, 0]
            return logits, mx.stack(new_ks, axis=0), mx.stack(new_vs, axis=0)

        self.c_step = mx.compile(step_fn)

    def prefill(self, token_ids: mx.array, n_loops: int = 1) -> Tuple[mx.array, Dict[str, Any]]:
        m = self.model
        _, T = token_ids.shape
        assert T <= self.cap, f"Prompt len {T} exceeds cap {self.cap}"
        x = self.e_eff[token_ids]
        n_h, n_kv, dh, D = self.cfg.n_heads, self.n_kv, self.d_head, self.cfg.d_model

        ks, vs = [], []
        for layer in m.layers:
            h = layer.norm1(x)
            q = layer.rope(layer.q_proj(h).reshape(1, T, n_h, dh).transpose(0, 2, 1, 3))
            k = layer.rope(layer.k_proj(h).reshape(1, T, n_kv, dh).transpose(0, 2, 1, 3))
            v = layer.v_proj(h).reshape(1, T, n_kv, dh).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=layer.scale, mask="causal")
            x = x + layer.o_proj(out.transpose(0, 2, 1, 3).reshape(1, T, D))
            x = x + layer.ffn(layer.norm2(x))

            k_buf = mx.zeros((1, n_kv, self.cap, dh), dtype=k.dtype)
            v_buf = mx.zeros((1, n_kv, self.cap, dh), dtype=v.dtype)
            k_buf[:, :, :T, :] = k
            v_buf[:, :, :T, :] = v
            ks.append(k_buf)
            vs.append(v_buf)

        logits = m.core_norm(x) @ self.e_eff.T
        return logits, {
            "k_stack": mx.stack(ks, axis=0),
            "v_stack": mx.stack(vs, axis=0),
            "offset": T,
        }

    def decode_one(self, tok_id: int, state: Dict[str, Any]) -> mx.array:
        pos = state["offset"]
        tok_arr = mx.array([[tok_id]], dtype=mx.int32)
        pos_arr = mx.array(pos, dtype=mx.int32)
        logits, state["k_stack"], state["v_stack"] = self.c_step(tok_arr, pos_arr, state["k_stack"], state["v_stack"])
        state["offset"] = pos + 1
        return logits

    def live_kv_fp16_kb(self, active_len: int, n_loops: int = 1) -> float:
        kv_bytes = self.n_layers * active_len * 2 * self.n_kv * self.d_head * 2
        return round(kv_bytes / 1024.0, 2)


def bench_compiled_decode_v2(
    engine,
    tokenizer: Tokenizer,
    prompt: str,
    n_tokens: int = 256,
    n_loops: int = 3,
    warmup_tokens: int = 32,
) -> Dict[str, float]:
    """Identical compiled greedy decode loop (zero NumPy logit copy overhead) for both BReC and Dense B0."""
    prompt_ids = list(tokenizer.encode(prompt).ids) or [0]

    # Warmup pass
    lp_w, st_w = engine.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
    nxt_w = int(mx.argmax(lp_w[0, -1, :]).item())
    for _ in range(max(1, warmup_tokens - 1)):
        if st_w["offset"] >= engine.cap:
            break
        lt_w = engine.decode_one(nxt_w, st_w)
        nxt_w = int(mx.argmax(lt_w).item())

    # Timed pass
    t0 = time.perf_counter()
    lp, st = engine.prefill(mx.array(prompt_ids, dtype=mx.int32)[None, :], n_loops=n_loops)
    nxt = int(mx.argmax(lp[0, -1, :]).item())
    prefill_ms = 1000.0 * (time.perf_counter() - t0)

    gen_bytes = bytearray(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
    n_emitted = 1
    td0 = time.perf_counter()
    for _ in range(max(1, n_tokens - 1)):
        if st["offset"] >= engine.cap:
            break
        lt = engine.decode_one(nxt, st)
        nxt = int(mx.argmax(lt).item())
        gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
        n_emitted += 1
    dec_sec = max(1e-6, time.perf_counter() - td0)
    return {
        "prompt_tokens": float(len(prompt_ids)),
        "tokens_emitted": float(n_emitted),
        "tok_per_sec": round(n_emitted / dec_sec, 1),
        "decode_bytes_per_sec": round(len(gen_bytes) / dec_sec, 1),
        "kv_fp16_kb": engine.live_kv_fp16_kb(st["offset"], n_loops=n_loops),
        "prefill_ms": round(prefill_ms, 2),
    }


# ==============================================================================
# 2. Matched-Bytes Long-Context & Full-Shard BPB Evaluation
# ==============================================================================

def _eval_shard_bpb(
    model,
    tok_arr: np.ndarray,
    tok_byte_lens_mx: mx.array,
    seq_len: int,
    batch_size: int = 8,
    max_seqs: int = 0,
    n_loops_override: int = 3,
) -> Dict[str, float]:
    n_seq = len(tok_arr) // seq_len
    if max_seqs > 0:
        n_seq = min(n_seq, max_seqs)
    if n_seq == 0:
        return {"bpb": 9.9999, "n_seqs": 0, "n_bytes": 0}
    windows = tok_arr[: n_seq * seq_len].reshape(n_seq, seq_len)
    bs = min(batch_size, n_seq)
    n_batches = n_seq // bs
    is_b0 = isinstance(model, DenseB0MuonRef)

    cum_nll, cum_bytes = 0.0, 0.0
    for bi in range(n_batches):
        x = mx.array(windows[bi * bs : (bi + 1) * bs], dtype=mx.int32)
        if is_b0:
            _, bpb, nb = model.compute_loss(x, tok_byte_lens_mx, include_mtp=False)
        else:
            _, bpb, nb = model.compute_loss(
                x, tok_byte_lens_mx, include_mtp=False, n_loops_override=n_loops_override, use_checkpoint=False
            )
        mx.eval(bpb, nb)
        bc = float(nb.item())
        cum_nll += float(bpb.item()) * math.log(2.0) * bc
        cum_bytes += bc

    return {
        "bpb": round(cum_nll / (max(1.0, cum_bytes) * math.log(2.0)), 4),
        "n_seqs": int(n_batches * bs),
        "n_bytes": int(round(cum_bytes)),
    }


def eval_matched_long_context_v2(
    model,
    val_code: np.ndarray,
    val_edu: np.ndarray,
    tok_byte_lens_mx: mx.array,
    base_seq_len: int,
    n_8k_seqs: int = 64,
    n_loops_override: int = 3,
) -> Dict[str, Any]:
    """
    Evaluates:
      - Full 4.19 MB shard at 2K
      - Exact SAME-BYTES prefix (n_8k_seqs * 4 * base_seq_len ~= 512 KB, 8x larger than legacy 64 KB)
        across 2K, 4K, and 8K so length-extrapolation deltas have ZERO slice bias.
    """
    c_full = _eval_shard_bpb(model, val_code, tok_byte_lens_mx, base_seq_len, batch_size=8, max_seqs=0, n_loops_override=n_loops_override)
    e_full = _eval_shard_bpb(model, val_edu, tok_byte_lens_mx, base_seq_len, batch_size=8, max_seqs=0, n_loops_override=n_loops_override)

    max_8k_c = min(n_8k_seqs, len(val_code) // (base_seq_len * 4))
    max_8k_e = min(n_8k_seqs, len(val_edu) // (base_seq_len * 4))
    c_slice = val_code[: max_8k_c * base_seq_len * 4]
    e_slice = val_edu[: max_8k_e * base_seq_len * 4]

    matched = {}
    for tag, mult, bs in [("2K", 1, 8), ("4K", 2, 4), ("8K", 4, 2)]:
        L = base_seq_len * mult
        rc = _eval_shard_bpb(model, c_slice, tok_byte_lens_mx, L, batch_size=bs, max_seqs=0, n_loops_override=n_loops_override)
        re = _eval_shard_bpb(model, e_slice, tok_byte_lens_mx, L, batch_size=bs, max_seqs=0, n_loops_override=n_loops_override)
        matched[tag] = {
            "code": rc["bpb"], "code_seqs": rc["n_seqs"],
            "edu": re["bpb"], "edu_seqs": re["n_seqs"],
        }

    return {
        "code_2k_full": c_full["bpb"],
        "edu_2k_full": e_full["bpb"],
        "matched_slice": matched,
        "code_delta_8k_vs_2k_same_bytes": round(matched["8K"]["code"] - matched["2K"]["code"], 4),
        "edu_delta_8k_vs_2k_same_bytes": round(matched["8K"]["edu"] - matched["2K"]["edu"], 4),
    }


# ==============================================================================
# 3. Calibrated Passkey Retrieval (48 Trials, Prefix-Aligned, True Greedy EM)
# ==============================================================================

def eval_passkey_v2(
    model,
    tokenizer: Tokenizer,
    tok_byte_lens_mx: mx.array,
    engine=None,
    contexts_bytes=(1024, 4096, 8192),
    n_trials: int = 48,
    n_loops: int = 3,
    seed: int = 123,
) -> Dict[str, Dict[str, float]]:
    """
    Calibrated Passkey Retrieval Probe:
      - Strips trailing space before prompt boundary and checks prefix alignment.
      - Computes digit-only teacher-forced BPB (never diluted by leading space token).
      - Computes true autoregressive greedy EM% and per-digit accuracy% using compiled engine if provided.
    """
    rng = np.random.default_rng(seed)
    filler_block = (
        "def process_record(items, threshold=10):\n"
        "    total = 0\n"
        "    for idx, val in enumerate(items):\n"
        "        if val > threshold:\n"
        "            total += (val - threshold) * (idx + 1)\n"
        "    return total\n\n"
    )
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)
    is_b0 = isinstance(model, DenseB0MuonRef)

    out = {}
    for ctx_b in contexts_bytes:
        tf_em, greedy_em, digit_ok, digit_tot, aligned = 0, 0, 0, 0, 0
        nll_sum, byte_sum = 0.0, 0.0
        for _ in range(n_trials):
            key_a = str(int(rng.integers(1000, 10000)))
            key_b = str(int(rng.integers(1000, 10000)))
            while key_b == key_a:
                key_b = str(int(rng.integers(1000, 10000)))

            header = f"secret_alpha = {key_a}\n"
            tail_clean = f"\nsecret_beta = {key_b}\n# check\nassert secret_beta == {key_b}\nassert secret_alpha =="
            pad_len = max(64, ctx_b - len(header) - len(tail_clean) - 1)
            filler = (filler_block * ((pad_len // len(filler_block)) + 2))[:pad_len]
            p_clean = header + filler + tail_clean
            full_str = p_clean + " " + key_a

            p_ids = list(tokenizer.encode(p_clean).ids)
            sp_ids = list(tokenizer.encode(p_clean + " ").ids)
            full_ids = list(tokenizer.encode(full_str).ids)
            if len(full_ids) <= len(p_ids):
                continue

            if full_ids[: len(p_ids)] == p_ids:
                aligned += 1
            # Locate pure digit span (excluding leading space if cleanly separated)
            d_start = len(sp_ids) if (full_ids[: len(sp_ids)] == sp_ids and len(full_ids) > len(sp_ids)) else len(p_ids)
            targ_digits = full_ids[d_start:]

            x = mx.array([full_ids], dtype=mx.int32)
            logits = model(x, e_eff=e_eff) if is_b0 else model(x, e_eff=e_eff, n_loops_override=n_loops)
            pred_slice = logits[0, d_start - 1 : len(full_ids) - 1, :]
            targ_mx = mx.array(targ_digits, dtype=mx.int32)
            ce = nn.losses.cross_entropy(pred_slice, targ_mx, reduction="none").astype(mx.float32)
            tf_preds = mx.argmax(pred_slice, axis=-1)
            mx.eval(ce, tf_preds)

            tf_np = np.asarray(tf_preds)
            tg_np = np.asarray(targ_digits)
            if np.array_equal(tf_np, tg_np):
                tf_em += 1
            nll_sum += float(mx.sum(ce).item())
            byte_sum += float(mx.sum(tok_byte_lens_mx[targ_mx].astype(mx.float32)).item())

            # True autoregressive greedy decode (uses compiled engine for speed)
            gen_bytes = bytearray()
            n_gen = len(full_ids) - len(p_ids) + 1
            if engine is not None and len(p_ids) + n_gen < engine.cap:
                lp, st = engine.prefill(mx.array([p_ids], dtype=mx.int32), n_loops=n_loops)
                nxt = int(mx.argmax(lp[0, -1, :]).item())
                gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
                for _ in range(n_gen - 1):
                    lt = engine.decode_one(nxt, st)
                    nxt = int(mx.argmax(lt).item())
                    gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))
            else:
                ctx = list(p_ids)
                for _ in range(n_gen):
                    xc = mx.array([ctx], dtype=mx.int32)
                    lg_c = model(xc, e_eff=e_eff) if is_b0 else model(xc, e_eff=e_eff, n_loops_override=n_loops)
                    nxt = int(mx.argmax(lg_c[0, -1, :]).item())
                    ctx.append(nxt)
                    gen_bytes.extend(byte_level_token_to_bytes(tokenizer.id_to_token(nxt)))

            pred_txt = bytes(gen_bytes).decode("utf-8", errors="ignore").strip()
            pred_digits = "".join(ch for ch in pred_txt if ch.isdigit())[: len(key_a)]
            if pred_digits == key_a:
                greedy_em += 1
            for a_ch, b_ch in zip(key_a, pred_digits):
                if a_ch == b_ch:
                    digit_ok += 1
            digit_tot += len(key_a)

        out[f"{ctx_b // 1024}K"] = {
            "greedy_em_pct": round(100.0 * greedy_em / max(1, n_trials), 1),
            "tf_em_pct": round(100.0 * tf_em / max(1, n_trials), 1),
            "digit_acc_pct": round(100.0 * digit_ok / max(1, digit_tot), 1),
            "digit_bpb": round(nll_sum / (max(1.0, byte_sum) * math.log(2.0)), 4),
            "prefix_aligned_frac": round(aligned / max(1, n_trials), 4),
            "n_trials": n_trials,
        }
    return out


# ==============================================================================
# 4. Zero-Leak Algorithmic Audit & Clean Disjoint Split Builder
# ==============================================================================

def extract_train_algo_lines(train_bin_path: Path) -> Set[str]:
    """Extracts all synthetic algorithmic lines from train.bin for exact leak auditing."""
    seen: Set[str] = set()
    with open(train_bin_path, "rb") as f:
        for raw in f:
            if raw.startswith((b"S=", b"ADD ", b"a=")):
                seen.add(raw.decode("utf-8", errors="ignore").strip())
    return seen


def audit_and_build_clean_algo_id(data_dir: Path, seed: int = 91234) -> Tuple[Dict[str, Any], Path]:
    """
    1. Audits data_dir/eval_algo_id.json against train.bin verbatim overlap.
    2. Builds data_dir/eval_algo_id_clean.json with 200 strictly unseen ID pairs (0 overlap).
    """
    train_lines = extract_train_algo_lines(data_dir / "train.bin")
    legacy_pairs = json.loads((data_dir / "eval_algo_id.json").read_text())

    leak_by_task = {name: {"leaked": 0, "total": 0} for name in TASK_NAMES.values()}
    total_leaked = 0
    for item in legacy_pairs:
        full_line = f"{item['prompt']}{item['answer']}".strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        leak_by_task[t_name]["total"] += 1
        if full_line in train_lines:
            leak_by_task[t_name]["leaked"] += 1
            total_leaked += 1

    clean_path = data_dir / "eval_algo_id_clean.json"
    if not clean_path.exists():
        rng = random.Random(seed)
        clean_pairs: List[Dict[str, Any]] = []
        clean_seen: Set[str] = set()
        # Balanced: 67 mod_chain, 67 multi_digit_add, 66 var_trace = 200 strictly unseen ID pairs
        targets = [(0, 67), (1, 67), (2, 66)]
        for task, count in targets:
            got = 0
            attempts = 0
            while got < count:
                attempts += 1
                # For mod_chain (task 0), 3-step space is 99.8% exhausted in train.bin; allow 4-step fallback
                if task == 0:
                    steps = 3 if (attempts < 4000 and rng.random() < 0.5) else 4
                    p, a = gen_mod_chain(rng, steps)
                elif task == 1:
                    digits = rng.randint(3, 4)
                    p, a = gen_multi_digit_add(rng, digits)
                else:
                    steps = rng.randint(3, 4)
                    p, a = gen_var_trace(rng, steps)
                line = f"{p}{a}".strip()
                if line in train_lines or line in clean_seen:
                    continue
                clean_seen.add(line)
                clean_pairs.append({"prompt": p, "answer": a, "task": task})
                got += 1
        rng.shuffle(clean_pairs)
        clean_path.write_text(json.dumps(clean_pairs, indent=2))

    # Double-check 0% leak on clean_path
    clean_pairs_check = json.loads(clean_path.read_text())
    clean_leaks = sum(1 for it in clean_pairs_check if f"{it['prompt']}{it['answer']}".strip() in train_lines)
    assert clean_leaks == 0, f"BUG: clean algo split has {clean_leaks} leaked pairs!"

    report = {
        "train_unique_algo_lines": len(train_lines),
        "legacy_total": len(legacy_pairs),
        "legacy_leaked_count": total_leaked,
        "legacy_leaked_pct": round(100.0 * total_leaked / max(1, len(legacy_pairs)), 1),
        "legacy_leak_by_task": {
            k: {
                "leaked": v["leaked"],
                "total": v["total"],
                "leaked_pct": round(100.0 * v["leaked"] / max(1, v["total"]), 1),
            }
            for k, v in leak_by_task.items()
        },
        "clean_path": str(clean_path),
        "clean_leaks_verified": clean_leaks,
    }
    return report, clean_path


def _greedy_generate_callable(
    model_call: Callable[[mx.array], mx.array],
    prompt: str,
    tokenizer: Tokenizer,
    seq_len: int,
    max_new_bytes: int = 16,
    stop_char: str = "\n",
) -> str:
    ids = list(tokenizer.encode(prompt).ids[-seq_len:]) or [0]
    gen_bytes = bytearray()
    stop_b = stop_char.encode("utf-8") if stop_char else b""
    while len(gen_bytes) < max_new_bytes:
        x = mx.array([ids[-seq_len:]], dtype=mx.int32)
        logits = model_call(x)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
        ids.append(nxt)
        raw_b = byte_level_token_to_bytes(tokenizer.id_to_token(nxt))
        if stop_b and stop_b in raw_b:
            gen_bytes.extend(raw_b[: raw_b.index(stop_b)])
            break
        gen_bytes.extend(raw_b)
    return bytes(gen_bytes[:max_new_bytes]).decode("utf-8", errors="replace")


def eval_algo_v2(
    model,
    tokenizer: Tokenizer,
    pairs_path: Path,
    train_lines: Optional[Set[str]] = None,
    max_samples: int = 200,
) -> Dict[str, Any]:
    """
    Universal zero-bypass Algo evaluator (works for BReC, Dense B0, and LoopCDWrapperV2).
    If train_lines is given, also reports exact accuracy on leaked vs unseen subsets.
    """
    pairs = json.loads(pairs_path.read_text())[:max_samples]
    e_eff = model.compute_effective_embeddings()
    mx.eval(e_eff)
    seq_len = int(model.cfg.seq_len)

    def _call(x: mx.array) -> mx.array:
        return model(x, e_eff=e_eff)

    correct = 0
    leaked_ok, leaked_tot, unseen_ok, unseen_tot = 0, 0, 0, 0
    per_task = {name: {"correct": 0, "total": 0} for name in TASK_NAMES.values()}
    total_nll, total_ans_bytes, prefix_aligned = 0.0, 0, 0

    for item in pairs:
        raw_p = item["prompt"]
        p_clean = _strip_single_trailing_space(raw_p)
        sep = raw_p[len(p_clean) :]
        ans = item["answer"].strip()
        t_name = TASK_NAMES.get(int(item.get("task", -1)), "other")
        per_task[t_name]["total"] += 1

        pred = _greedy_generate_callable(_call, p_clean, tokenizer, seq_len=seq_len, max_new_bytes=16, stop_char="\n")
        is_ok = pred.strip() == ans
        if is_ok:
            correct += 1
            per_task[t_name]["correct"] += 1

        if train_lines is not None:
            is_leak = f"{raw_p}{ans}".strip() in train_lines
            if is_leak:
                leaked_tot += 1
                if is_ok:
                    leaked_ok += 1
            else:
                unseen_tot += 1
                if is_ok:
                    unseen_ok += 1

        p_ids = tokenizer.encode("\n" + p_clean).ids[-seq_len:]
        f_ids = tokenizer.encode("\n" + p_clean + sep + ans + "\n").ids[-seq_len:]
        if f_ids[: len(p_ids)] == p_ids:
            prefix_aligned += 1
            x = mx.array([f_ids], dtype=mx.int32)
            logits = _call(x)
            ce = nn.losses.cross_entropy(logits[:, :-1, :], x[:, 1:], reduction="none")[0].astype(mx.float32)
            ans_nll = mx.sum(ce[len(p_ids) - 1 :])
            mx.eval(ans_nll)
            total_nll += float(ans_nll.item())
        total_ans_bytes += len((sep + ans + "\n").encode("utf-8"))

    n = max(1, len(pairs))
    res: Dict[str, Any] = {
        "exact_match": round(correct / n, 4),
        "answer_bpb": round(total_nll / (max(1, total_ans_bytes) * math.log(2.0)), 4),
        "prefix_aligned_frac": round(prefix_aligned / n, 4),
        "correct": correct,
        "total": len(pairs),
        "by_task": {k: round(v["correct"] / max(1, v["total"]), 4) for k, v in per_task.items()},
    }
    if train_lines is not None:
        res["leaked_subset"] = {"correct": leaked_ok, "total": leaked_tot, "em": round(leaked_ok / max(1, leaked_tot), 4)}
        res["unseen_subset"] = {"correct": unseen_ok, "total": unseen_tot, "em": round(unseen_ok / max(1, unseen_tot), 4)}
    return res


# ==============================================================================
# 5. Non-Bypassing LoopCDWrapperV2 (Fixes M36 .generate() Bypass Bug)
# ==============================================================================

class LoopCDWrapperV2:
    """
    Fixed Apple LoopCD wrapper (arXiv:2610.02185):
    Routes BOTH __call__() and generate() through LoopCD-guided logits (zero bypass).
    """

    def __init__(self, model: BReCV14Model, n_loops: int = 3, mode: str = "hidden", omega: float = 0.25):
        self.model = model
        self.cfg = model.cfg
        self.n_loops = int(n_loops)
        self.mode = mode
        self.omega = float(omega)
        self.call_count = 0

    def compute_effective_embeddings(self, *args, **kwargs):
        return self.model.compute_effective_embeddings(*args, **kwargs)

    def __call__(self, token_ids: mx.array, e_eff=None, n_loops_override=None, use_checkpoint: bool = False):
        self.call_count += 1
        r_use = self.n_loops if n_loops_override is None else int(n_loops_override)
        h_final, e_eff, h_r1, _, swa_mask, v0, _ = self.model._forward_all(
            token_ids, e_eff=e_eff, n_loops_override=r_use, use_checkpoint=False
        )
        if self.mode == "base" or self.omega == 0.0 or r_use < 2:
            return h_final @ e_eff.T
        h1_coda = self.model.core_norm(self.model.coda(h_r1, swa_mask=swa_mask, v0=v0))
        if self.mode == "hidden":
            return (h_final + self.omega * (h_final - h1_coda)) @ e_eff.T
        if self.mode == "logits_adaptive":
            z_r = (h_final @ e_eff.T).astype(mx.float32)
            z_1 = (h1_coda @ e_eff.T).astype(mx.float32)
            probs = mx.softmax(z_r, axis=-1)
            top2 = mx.sort(mx.partition(probs, kth=-2, axis=-1)[..., -2:], axis=-1)
            margin = top2[..., 1:2] - top2[..., 0:1]
            return (z_r + (self.omega * (1.0 - margin)) * (z_r - z_1)).astype(h_final.dtype)
        raise ValueError(f"Unknown LoopCD mode: {self.mode}")

    def generate(
        self, prompt: str, tokenizer: Tokenizer, max_new_bytes: int = 16, temperature: float = 0.0, stop_char: str = "\n"
    ) -> Tuple[str, Dict[str, float]]:
        e_eff = self.compute_effective_embeddings()
        mx.eval(e_eff)
        txt = _greedy_generate_callable(
            lambda x: self(x, e_eff=e_eff), prompt, tokenizer, seq_len=int(self.cfg.seq_len),
            max_new_bytes=max_new_bytes, stop_char=stop_char,
        )
        return txt, {"bytes_generated": float(len(txt.encode("utf-8")))}
