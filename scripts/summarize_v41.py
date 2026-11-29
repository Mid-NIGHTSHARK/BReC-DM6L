"""Prints clean Markdown scorecards for Gate A (Pure Algorithmic) and Gate B (Fair Mixed 26.2 MB)."""
import json
from pathlib import Path


def _last_pretrain(metrics_path: Path):
    if not metrics_path.exists():
        return {}
    last = {}
    for line in metrics_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "pretrain":
            last = r
    return last


def print_gate_a():
    print("## Gate A: Pure Algorithmic Extrapolation Sandbox (10.49 MB, 150 ID / 150 OOD)\n")
    print(
        "| Run | Params | Peak GB | B/s | ID BPB | OOD BPB | 1xKV Gap (ID) | "
        "ID EM (mod / add / var) | OOD EM (mod / add / var) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    rows = [
        ("Base-Fair-20M (+SoftMTP)", "runs/gateA_base20m", "eval_report.json", "R=1"),
        ("BReC-v4.1-20M-R1 (0-loop)", "runs/gateA_brec20m_r1", "eval_report.json", "R=1"),
        ("BReC-v4.1-20M Pre-BeNice (R=4)", "runs/gateA_brec20m", "eval_pre_benice.json", "R=4"),
        ("BReC-v4.1-20M Pre-BeNice (R=8)", "runs/gateA_brec20m", "eval_pre_benice.json", "R=8"),
        ("BReC-v4.1-20M Post-BeNice (R=4)", "runs/gateA_brec20m", "eval_report.json", "R=4"),
        ("BReC-v4.1-20M Post-BeNice (R=8)", "runs/gateA_brec20m", "eval_report.json", "R=8"),
    ]
    for label, d_str, ev_name, r_key in rows:
        d = Path(d_str)
        if not (d / ev_name).exists():
            print(f"| {label} | MISSING | - | - | - | - | - | - | - |")
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        ev = json.loads((d / ev_name).read_text())
        rec = _last_pretrain(d / "metrics.jsonl")
        pm = meta["params"]["total"] / 1e6
        pg = rec.get("peak_gb", 0.0)
        bps = rec.get("bytes_per_sec", 0.0)

        id_b = ev["bpb"].get("val_algo_id", {}).get("full_kv_bpb", float("nan"))
        ood_b = ev["bpb"].get("val_algo_ood", {}).get("full_kv_bpb", float("nan"))
        if "shared_kv_bpb" in ev["bpb"].get("val_algo_id", {}):
            kvg = f"{ev['bpb']['val_algo_id']['shared_kv_bpb'] - id_b:+.4f}"
        else:
            kvg = "N/A"

        def _fmt(split):
            s = ev.get("algo", {}).get(split, {}).get(r_key, {})
            bt = s.get("by_task", {})
            em = s.get("exact_match", 0.0) * 100
            m = bt.get("mod_chain", 0.0) * 100
            a = bt.get("multi_digit_add", 0.0) * 100
            v = bt.get("var_trace", 0.0) * 100
            return f"**{em:.1f}%** ({m:.0f}/{a:.0f}/{v:.0f})"

        print(
            f"| {label} | {pm:.2f}M | {pg:.2f} | {bps:,.0f} | {id_b:.4f} | {ood_b:.4f} | {kvg} | "
            f"{_fmt('eval_algo_id')} | {_fmt('eval_algo_ood')} |"
        )


def print_gate_b():
    print("\n## Gate B: Fair Mixed 26.21 MB Shootout (Exact ~2050-Byte Context + Soft-MTP Parity)\n")
    print(
        "| Run | Params | Act/Byte | Peak GB | B/s | Edu BPB | Code BPB | Algo-ID BPB | Algo-OOD BPB | "
        "1xKV Gap (Code) | EM-ID | EM-OOD | Py B/pass |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    rows = [
        ("Base-Fair-20M (+SoftMTP)", "runs/gateB_base20m", "eval_report.json", "R=1"),
        ("Base-Fair-36M (+SoftMTP)", "runs/gateB_base36m", "eval_report.json", "R=1"),
        ("BReC-v4.1-20M-R1 (0-loop)", "runs/gateB_brec20m_r1", "eval_report.json", "R=1"),
        ("BReC-v4.1-20M Pre-BeNice", "runs/gateB_brec20m", "eval_pre_benice.json", "R=4"),
        ("BReC-v4.1-20M Post-BeNice", "runs/gateB_brec20m", "eval_report.json", "R=4"),
    ]
    for label, d_str, ev_name, r_key in rows:
        d = Path(d_str)
        if not (d / ev_name).exists():
            print(f"| {label} | MISSING | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        ev = json.loads((d / ev_name).read_text())
        rec = _last_pretrain(d / "metrics.jsonl")
        pm = meta["params"]["total"] / 1e6
        apb = meta.get("active_params_per_byte", 0.0) / 1e6
        pg = rec.get("peak_gb", 0.0)
        bps = rec.get("bytes_per_sec", 0.0)

        bpb = ev.get("bpb", {})
        edu = bpb.get("val_edu", {}).get("full_kv_bpb", float("nan"))
        code = bpb.get("val_code", {}).get("full_kv_bpb", float("nan"))
        aid = bpb.get("val_algo_id", {}).get("full_kv_bpb", float("nan"))
        aood = bpb.get("val_algo_ood", {}).get("full_kv_bpb", float("nan"))
        kvg = f"{bpb['val_code']['shared_kv_bpb'] - code:+.4f}" if "shared_kv_bpb" in bpb.get("val_code", {}) else "N/A"

        em_id = ev.get("algo", {}).get("eval_algo_id", {}).get(r_key, {}).get("exact_match", 0.0) * 100
        em_ood = ev.get("algo", {}).get("eval_algo_ood", {}).get(r_key, {}).get("exact_match", 0.0) * 100
        py_bpp = ev.get("demo_generations", {}).get("python", {}).get("speculative_stats", {}).get("bytes_per_pass", 1.0)

        print(
            f"| {label} | {pm:.2f}M | {apb:.2f}M | {pg:.2f} | {bps:,.0f} | "
            f"{edu:.4f} | {code:.4f} | {aid:.4f} | {aood:.4f} | {kvg} | {em_id:.1f}% | {em_ood:.1f}% | {py_bpp:.2f} |"
        )


if __name__ == "__main__":
    print_gate_a()
    print_gate_b()
