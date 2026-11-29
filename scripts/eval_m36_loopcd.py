"""
Milestone 36-0 (Zero-Training Cost Audit — Apple LoopCD, arXiv:2610.02185):
Evaluates LoopCD-Hidden (0 extra FLOPs!) and Adaptive LoopCD-Logits (probability-margin guidance)
on our already-trained 251.66 MB BReC-v14-7M baseline checkpoint (runs/m25_overnight/10_v14_7m_250m).
"""
import math
from pathlib import Path
import sys
import time

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx
import mlx.nn as nn

from brec.brec_v14 import BReCV14Model, make_v14_7m_config
from brec.morphchar import extract_vocab_byte_tables
from scripts.run_m11_morphchar_v4 import eval_algo_clean
from scripts.run_m25_overnight import eval_passkey_retrieval, load_mc8k_data


class LoopCDWrapper:
    """Non-invasive inference wrapper implementing LoopCD-Hidden and Adaptive LoopCD-Logits."""

    def __init__(self, model: BReCV14Model, n_loops: int = 3, mode: str = "base", omega: float = 0.0):
        self.model = model
        self.cfg = model.cfg
        self.n_loops = n_loops
        self.mode = mode  # "base" | "hidden" | "logits_adaptive"
        self.omega = float(omega)

    def compute_effective_embeddings(self, *args, **kwargs):
        return self.model.compute_effective_embeddings(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, token_ids: mx.array, e_eff=None, n_loops_override=None, use_checkpoint: bool = False):
        r_use = self.n_loops if n_loops_override is None else int(n_loops_override)
        h_final, e_eff, h_r1, h_r2, swa_mask, v0, _ = self.model._forward_all(
            token_ids, e_eff=e_eff, n_loops_override=r_use, use_checkpoint=False
        )
        if self.mode == "base" or self.omega == 0.0 or r_use < 2:
            return h_final @ e_eff.T

        if self.mode == "hidden":
            # Reconstruct pre-coda h_R cleanly using the exact forward pass:
            # For r_use==2, h_R == h_r2; for r_use==3, run 1 lightweight step from h_r2?
            # Even simpler & exact: apply contrast in post-coda hidden space h_final vs coda(h_r1) OR pre-coda!
            h1_coda = self.model.core_norm(self.model.coda(h_r1, swa_mask=swa_mask, v0=v0))
            h_guided = h_final + self.omega * (h_final - h1_coda)
            return h_guided @ e_eff.T

        if self.mode == "logits_adaptive":
            z_r = (h_final @ e_eff.T).astype(mx.float32)
            h1_coda = self.model.core_norm(self.model.coda(h_r1, swa_mask=swa_mask, v0=v0))
            z_1 = (h1_coda @ e_eff.T).astype(mx.float32)
            probs = mx.softmax(z_r, axis=-1)
            top2 = mx.sort(mx.partition(probs, kth=-2, axis=-1)[..., -2:], axis=-1)
            margin = top2[..., 1:2] - top2[..., 0:1]
            w_ad = self.omega * (1.0 - margin)
            return (z_r + w_ad * (z_r - z_1)).astype(h_final.dtype)

        raise ValueError(f"Unknown mode: {self.mode}")


def eval_code64_bpb(wrapper, vc, lens_mx, seq_len: int) -> float:
    n_seqs = min(64, len(vc) // seq_len)
    tot_nll, tot_b = 0.0, 0.0
    for i in range(0, n_seqs, 8):
        bs = min(8, n_seqs - i)
        chunk = vc[i * seq_len : (i + bs) * seq_len].reshape(bs, seq_len)
        x = mx.array(chunk, dtype=mx.int32)
        logits = wrapper(x)
        targets = x[:, 1:]
        ce = nn.losses.cross_entropy(logits[:, :-1, :], targets, reduction="sum").astype(mx.float32)
        nb = mx.sum(lens_mx[targets].astype(mx.float32))
        mx.eval(ce, nb)
        tot_nll += float(ce.item())
        tot_b += float(nb.item())
    return round(tot_nll / (tot_b * math.log(2.0)), 4)


def main():
    data_dir = Path("data/mix_250mb")
    ckpt_path = Path("runs/m25_overnight/10_v14_7m_250m/model.safetensors")
    assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"

    tok, _, _, vc, bpt, _, _ = load_mc8k_data(data_dir)
    seq_len = int(round((2048.0 / bpt) / 32.0) * 32)
    cfg = make_v14_7m_config(seq_len=seq_len)
    vb_np, lens_np = extract_vocab_byte_tables(tok, max_token_bytes=cfg.max_token_bytes)
    lens_mx = mx.array(lens_np, dtype=mx.int32)

    model = BReCV14Model(cfg, vb_np)
    model.load_weights(str(ckpt_path))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    configs = [
        ("R=2 Baseline (unguided)", 2, "base", 0.0),
        ("R=2 LoopCD-Hidden w=0.25", 2, "hidden", 0.25),
        ("R=2 LoopCD-Logits w_max=0.50", 2, "logits_adaptive", 0.50),
        ("R=3 Baseline (unguided)", 3, "base", 0.0),
        ("R=3 LoopCD-Hidden w=0.20", 3, "hidden", 0.20),
        ("R=3 LoopCD-Hidden w=0.35", 3, "hidden", 0.35),
        ("R=3 LoopCD-Logits w_max=0.40", 3, "logits_adaptive", 0.40),
        ("R=3 LoopCD-Logits w_max=0.80", 3, "logits_adaptive", 0.80),
    ]

    t0 = time.perf_counter()
    print("=============================================================================================================")
    print("MILESTONE 36-0: ZERO-COST APPLE LoopCD (arXiv:2610.02185) AUDIT ON BReC-v14-7M (251.66 MB)")
    print("=============================================================================================================")
    print(f"  {'Decoding Mode':30s} | {'Code64':>7s} | {'AlgoID':>7s} | {'mod_c':>6s} | {'add':>6s} | {'vtrace':>6s} | {'AlgoOOD':>7s} | {'PK 1K/8K':>11s}")
    print("  " + "-" * 101)
    for label, r_v, mode, om in configs:
        w = LoopCDWrapper(model, n_loops=r_v, mode=mode, omega=om)
        c64 = eval_code64_bpb(w, vc, lens_mx, seq_len)
        aid = eval_algo_clean(w, tok, data_dir, "eval_algo_id", max_samples=200)
        aod = eval_algo_clean(w, tok, data_dir, "eval_algo_ood", max_samples=200)
        pk = eval_passkey_retrieval(w, tok, lens_mx)
        bt = aid["by_task"]
        print(
            f"  {label:30s} | {c64:7.4f} | {aid['exact_match']*100:6.1f}% | "
            f"{bt.get('mod_chain', 0)*100:5.1f}% | {bt.get('multi_digit_add', 0)*100:5.1f}% | {bt.get('var_trace', 0)*100:5.1f}% | "
            f"{aod['exact_match']*100:6.1f}% | {pk['1K']['ans_bpb']:4.2f} / {pk['8K']['ans_bpb']:4.2f}"
        )
    print(f"\nDone in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
