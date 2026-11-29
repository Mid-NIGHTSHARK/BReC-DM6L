"""
Aggregates all runs/race26m_* checkpoints into a clean Markdown scientific scorecard
covering unique params, peak RAM, throughput, held-out BPB (Edu/Code/Algo-ID/Algo-OOD),
BeNice! 1x KV gap, exact-match accuracy, and self-speculative bytes/pass.
"""
import json
from pathlib import Path


RUN_ORDER = [
    ("Base-Param-36M (Dense BPE)", "runs/race26m_base36m"),
    ("Base-FLOP-85M  (Dense BPE)", "runs/race26m_base85m"),
    ("BReC-v3 Full   (32.5M)", "runs/race26m_brec_v3"),
    ("Abl-A: No Prior Warmup", "runs/race26m_abl_noprior"),
    ("Abl-B: No Soft-MTP (Hard)", "runs/race26m_abl_nomtp"),
    ("Abl-C: Plain Loop (No Parcae)", "runs/race26m_abl_plainloop"),
]


def _last_pretrain_rec(metrics_path: Path):
    if not metrics_path.exists():
        return {}
    last = {}
    for line in metrics_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "pretrain":
            last = r
    return last


def main():
    print("## Milestone 4: Complete 26.21 MB Ablation & Compute-Parity Matrix\n")
    hdr = (
        "| Run | Params | Peak GB | B/sec | Edu BPB | Code BPB | Algo-ID BPB | Algo-OOD BPB | "
        "1xKV Gap (Code) | EM-ID | EM-OOD | Py B/pass |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    print(hdr)
    print(sep)

    for label, rel_dir in RUN_ORDER:
        d = Path(rel_dir)
        meta_p = d / "run_meta.json"
        eval_p = d / "eval_report.json"
        if not (meta_p.exists() and eval_p.exists()):
            print(f"| {label} | MISSING | - | - | - | - | - | - | - | - | - | - |")
            continue

        meta = json.loads(meta_p.read_text())
        ev = json.loads(eval_p.read_text())
        rec = _last_pretrain_rec(d / "metrics.jsonl")

        params_m = meta["params"]["total"] / 1e6
        peak_gb = rec.get("peak_gb", 0.0)
        bps = rec.get("bytes_per_sec", 0.0)

        bpb = ev.get("bpb", {})
        edu = bpb.get("val_edu", {}).get("full_kv_bpb", float("nan"))
        code = bpb.get("val_code", {}).get("full_kv_bpb", float("nan"))
        aid = bpb.get("val_algo_id", {}).get("full_kv_bpb", float("nan"))
        aood = bpb.get("val_algo_ood", {}).get("full_kv_bpb", float("nan"))

        if "shared_kv_bpb" in bpb.get("val_code", {}):
            kv_gap = f"{bpb['val_code']['shared_kv_bpb'] - code:+.4f}"
        else:
            kv_gap = "N/A"

        algo = ev.get("algo", {})
        r_key = "R=4" if meta["arch"] == "brec" else "R=1"
        em_id = algo.get("eval_algo_id", {}).get(r_key, {}).get("exact_match", 0.0) * 100.0
        em_ood = algo.get("eval_algo_ood", {}).get(r_key, {}).get("exact_match", 0.0) * 100.0

        py_bpp = (
            ev.get("demo_generations", {})
            .get("python", {})
            .get("speculative_stats", {})
            .get("bytes_per_pass", 1.0)
        )

        print(
            f"| {label} | {params_m:.2f}M | {peak_gb:.2f} | {bps:,.0f} | "
            f"{edu:.4f} | {code:.4f} | {aid:.4f} | {aood:.4f} | "
            f"{kv_gap} | {em_id:.1f}% | {em_ood:.1f}% | {py_bpp:.2f} |"
        )


if __name__ == "__main__":
    main()
