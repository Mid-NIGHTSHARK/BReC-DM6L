"""20-second forensic audit of M55 multi_digit_add collapse vs M54-B / M54-C."""
import json
from pathlib import Path
import sys

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import numpy as np

from brec.brec_dm6l_m54 import build_m54_model
from brec.brec_dm6l_m55 import build_m55_model
from brec.eval_v2 import audit_and_build_clean_algo_id, eval_algo_v2
from brec.morphchar import extract_vocab_byte_tables
from brec.morphloop import make_swa_mask
from scripts.run_m25_overnight import load_mc8k_data


def _greedy_gen(model, tok, prompt: str, max_new: int = 16) -> str:
    ids = tok.encode(prompt).ids
    out_ids = []
    for _ in range(max_new):
        x = mx.array([ids + out_ids], dtype=mx.int32)
        logits = model(x, use_checkpoint=False)[0, -1, :]
        nxt = int(mx.argmax(logits).item())
        out_ids.append(nxt)
        s = tok.decode(out_ids)
        if "\n" in s:
            break
    return tok.decode(out_ids)


def _engram_alpha_stats(model, token_ids: mx.array, is_m55: bool) -> dict:
    e_eff = model.compute_effective_embeddings()
    x = e_eff[token_ids]
    swa_mask = make_swa_mask(token_ids.shape[1], model.cfg.swa_window, dtype=x.dtype)
    h, _ = model.local_0(x, swa_mask=swa_mask, return_v=True)

    eng = model.engram
    _, L, _ = h.shape
    u0 = token_ids.astype(mx.uint32) + eng._one_u32
    u_pad = mx.pad(u0, [(0, 0), (2, 0)], constant_values=0)
    u1, u2 = u_pad[:, 1 : 1 + L], u_pad[:, 0:L]

    if is_m55:
        e_t = eng._lookup_vectorized(u0, u1, u2).astype(h.dtype)
        k_e, v_e = mx.split(eng.w_kv(e_t), 2, axis=-1)
        dot = mx.sum(eng.h_norm(h).astype(mx.float32) * eng.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True)
        alpha = mx.sigmoid(dot * eng.inv_sqrt_d + eng.gate_bias)
    else:
        e_t = eng._lookup_ngrams(u0, u1, u2).astype(h.dtype)
        k_e, v_e = eng.w_k(e_t), eng.w_v(e_t)
        dot = mx.sum(eng.h_norm(h).astype(mx.float32) * eng.k_norm(k_e).astype(mx.float32), axis=-1, keepdims=True)
        alpha = mx.sigmoid(dot * eng.inv_sqrt_d)

    v_rms = mx.sqrt(mx.mean((alpha.astype(h.dtype) * v_e).astype(mx.float32) ** 2))
    h_rms = mx.sqrt(mx.mean(h.astype(mx.float32) ** 2))
    mx.eval(alpha, v_rms, h_rms)
    a_np = np.array(alpha).reshape(-1)
    return {
        "alpha_mean": round(float(a_np.mean()), 4),
        "alpha_p10": round(float(np.percentile(a_np, 10)), 4),
        "alpha_p90": round(float(np.percentile(a_np, 90)), 4),
        "v_over_h_rms": round(float(v_rms.item() / max(1e-6, h_rms.item())), 4),
    }


def main():
    data_dir = Path("data/mix_250mb")
    out_root = Path("runs/m25_overnight")
    tok, _, ve, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    vb_np, _ = extract_vocab_byte_tables(tok, max_token_bytes=16)
    _, clean_algo_path = audit_and_build_clean_algo_id(data_dir)

    raw_items = json.loads(clean_algo_path.read_text())
    items = raw_items["samples"] if isinstance(raw_items, dict) and "samples" in raw_items else raw_items
    add_items = [it for it in items if it.get("task") == "multi_digit_add" or (isinstance(it.get("task"), int) and ";" not in it.get("prompt", "") and "+" in it.get("prompt", ""))]
    var_items = [it for it in items if it.get("task") in ("var_trace", 2)]
    print(f"Loaded {len(items)} clean algo items | sample keys={list(add_items[0].keys())}")

    def _load(builder, key, ckpt_sub):
        m, _ = builder(key, seq_len, vb_np)
        m.load_weights(str(out_root / ckpt_sub / "model.safetensors"))
        m.set_dtype(mx.bfloat16)
        mx.eval(m.parameters())
        return m

    m30 = _load(build_m54_model, "dm6l_v2_gdn2", "30_dm6l_v2_gdn2_9m_250m")
    m31 = _load(build_m54_model, "dm6l_v2_engram", "31_dm6l_v2_engram_9m_250m")
    m32 = _load(build_m55_model, "dm6l_v2_fast", "32_dm6l_v2_fast_13m_250m")
    m33 = _load(build_m55_model, "dm6l_v2_full", "33_dm6l_v2_full_14m_250m")

    print("\n=== 1. FIRST 12 `multi_digit_add` PREDICTIONS (M54-B vs M55-A vs M55-B) ===")
    for i, it in enumerate(add_items[:12]):
        pr = it.get("prompt", it.get("input", ""))
        tgt = str(it.get("target", it.get("answer", it.get("expected", ""))))
        p30 = _greedy_gen(m30, tok, pr, max_new=14).strip()
        p32 = _greedy_gen(m32, tok, pr, max_new=14).strip()
        p33 = _greedy_gen(m33, tok, pr, max_new=14).strip()
        print(f"  [{i:02d}] prompt={pr!r} | target={tgt!r} | M54-B={p30!r} | M55-A={p32!r} | M55-B={p33!r}")

    print("\n=== 2. ENGRAM GATE `alpha` & RESIDUAL RATIO BY DOMAIN (M54-C vs M55-A vs M55-B) ===")
    add_text = "\n".join(it.get("prompt", "") + str(it.get("target", it.get("answer", ""))) for it in add_items[:20])
    var_text = "\n".join(it.get("prompt", "") + str(it.get("target", it.get("answer", ""))) for it in var_items[:20])
    pk_text = "The secret passkey is 849201. Remember 849201. Code: 519374, 284061, 907312, 461829.\n" * 6
    probes = {
        "multi_digit_add": mx.array([tok.encode(add_text).ids[:256]], dtype=mx.int32),
        "var_trace": mx.array([tok.encode(var_text).ids[:256]], dtype=mx.int32),
        "passkey_digits": mx.array([tok.encode(pk_text).ids[:256]], dtype=mx.int32),
        "val_code": mx.array(np.asarray(vc[:256], dtype=np.int32))[None, :],
        "val_edu": mx.array(np.asarray(ve[:256], dtype=np.int32))[None, :],
    }
    for name, mod, is_m55 in [("M54-C (Run 31)", m31, False), ("M55-A (Run 32)", m32, True), ("M55-B (Run 33)", m33, True)]:
        print(f"  -- {name} --")
        for dom, tids in probes.items():
            print(f"    {dom:16s}: {_engram_alpha_stats(mod, tids, is_m55)}")

    print("\n=== 3. INFERENCE-TIME ENGRAM ABLATION ON M55-B (ZEROING `engram.w_kv`) ===")
    m33.engram.w_kv.weight = mx.zeros_like(m33.engram.w_kv.weight)
    mx.eval(m33.parameters())
    ab_clean = eval_algo_v2(m33, tok, clean_algo_path, max_samples=200)
    ab_ood = eval_algo_v2(m33, tok, data_dir / "eval_algo_ood.json", max_samples=200)
    print(f"  M55-B (Engram zeroed at eval): ID={ab_clean['exact_match']*100:.1f}% {ab_clean['by_task']} | OOD={ab_ood['exact_match']*100:.1f}% {ab_ood['by_task']}")


if __name__ == "__main__":
    main()
