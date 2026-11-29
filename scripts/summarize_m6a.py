"""
Milestone 6A Scorecard: Compares R4b (Core-Conditioned Gate 2 + 15% Mem Dropout)
directly against R4, R5, R3, R1, B0 (Base-Fair-20M), and B1 (Base-Fair-36M) on 26.21 MB.
"""
import json
from pathlib import Path


RUNS = [
    ("B0: Base-Fair-20M (+SoftMTP)", "runs/gateB_base20m", "R=1"),
    ("B1: Base-Fair-36M (+SoftMTP)", "runs/gateB_base36m", "R=1"),
    ("R1: H-Byte-20M (6L, No Mem)", "runs/m5a_r1_hbyte20m", "R=1"),
    ("R3: ByteHash-20M (6L, 1.5M)", "runs/m5a_r3_bytehash20m", "R=1"),
    ("R5: ByteHash-v2-SG (1-Gate)", "runs/m5b_r5_bytehash_v2_sg", "R=1"),
    ("R4: ByteHash-v2-Dual (SkipQ)", "runs/m5b_r4_bytehash_v2", "R=1"),
    ("R4b: ByteHash-v2b (CoreQ+Drop)", "runs/m6a_r4b_bytehash_v2b", "R=1"),
]


def _last_pretrain(metrics_path: Path):
    if not metrics_path.exists():
        return {}
    last = {}
    for line in metrics_path.read_text().splitlines():
        r = json.loads(line)
        if r.get("phase") == "pretrain":
            last = r
    return last


def main():
    print("## Milestone 6A: Complete Controlled 26.21 MB Scorecard (R4b Pre-Flight Gate)\n")
    print(
        "| Run | Params | Mem P | Act/Byte | Peak GB | B/s | Edu BPB | Code BPB | "
        "Algo-ID | Algo-OOD | EM-ID | EM-OOD | Py B/pass |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for label, d_str, r_key in RUNS:
        d = Path(d_str)
        if not (d / "eval_report.json").exists():
            print(f"| {label} | MISSING | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        meta = json.loads((d / "run_meta.json").read_text())
        ev = json.loads((d / "eval_report.json").read_text())
        rec = _last_pretrain(d / "metrics.jsonl")

        pm = meta["params"]["total"] / 1e6
        mm = meta["params"].get("byte_memory", meta["params"].get("embedding", 0)) / 1e6
        apb = meta.get("active_params_per_byte", 0.0) / 1e6
        pg = rec.get("peak_gb", 0.0)
        bps = rec.get("bytes_per_sec", 0.0)

        bpb = ev.get("bpb", {})
        edu = bpb.get("val_edu", {}).get("full_kv_bpb", float("nan"))
        code = bpb.get("val_code", {}).get("full_kv_bpb", float("nan"))
        aid = bpb.get("val_algo_id", {}).get("full_kv_bpb", float("nan"))
        aood = bpb.get("val_algo_ood", {}).get("full_kv_bpb", float("nan"))

        em_id = ev.get("algo", {}).get("eval_algo_id", {}).get(r_key, {}).get("exact_match", 0.0) * 100
        em_ood = ev.get("algo", {}).get("eval_algo_ood", {}).get(r_key, {}).get("exact_match", 0.0) * 100
        py_bpp = ev.get("demo_generations", {}).get("python", {}).get("speculative_stats", {}).get("bytes_per_pass", 1.0)

        print(
            f"| {label} | {pm:.2f}M | {mm:.2f}M | {apb:.2f}M | {pg:.2f} | {bps:,.0f} | "
            f"{edu:.4f} | {code:.4f} | {aid:.4f} | {aood:.4f} | {em_id:.1f}% | {em_ood:.1f}% | {py_bpp:.2f} |"
        )

    print("\n## Bytes-to-Target-BPB Learning Curves (6.55 -> 13.1 -> 19.7 -> 26.2 MB)\n")
    for label, d_str, _ in RUNS:
        mp = Path(d_str) / "metrics.jsonl"
        if not mp.exists():
            continue
        pts = []
        meta = json.loads((Path(d_str) / "run_meta.json").read_text())
        bpt_scale = (3.0505 / 3.213) if meta["arch"] == "dense" else 1.0
        for line in mp.read_text().splitlines():
            r = json.loads(line)
            if "val_bpb" in r:
                mb = r.get("bytes_seen", 0) / 1e6
                vc = r["val_bpb"] * bpt_scale
                if "val_edu_bpb" in r:
                    pts.append(f"{mb:4.1f}MB: code={vc:.3f}/edu={r['val_edu_bpb']:.3f}")
                else:
                    pts.append(f"{mb:4.1f}MB: code={vc:.3f}")
        print(f"  {label:32s} | " + " -> ".join(pts))

    print("\n## Side-by-Side Sampled Generations (R4b vs R4 vs B0)\n")
    for label, d_str in [
        ("B0: Base-Fair-20M", "runs/gateB_base20m"),
        ("R4: ByteHash-v2-Dual", "runs/m5b_r4_bytehash_v2"),
        ("R4b: ByteHash-v2b (CoreQ+Drop)", "runs/m6a_r4b_bytehash_v2b"),
    ]:
        ep = Path(d_str) / "eval_report.json"
        if not ep.exists():
            continue
        ev = json.loads(ep.read_text())
        dg = ev.get("demo_generations", {})
        print(f"  [{label}]")
        for tag in ("english", "python"):
            if tag in dg:
                s = dg[tag].get("sampled_output", "").replace("\n", "\\n")
                print(f"    {tag:7s}: {s}")


if __name__ == "__main__":
    main()
