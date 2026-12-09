"""Aggregate BathyMatch experiment outputs (`test_metrics.json`) into Markdown and JSON tables.

Example:
    python scripts/summarize_all.py --runs-dir runs --output-dir runs/summary
"""

import argparse
import json
from pathlib import Path


def extract_row(run_dir: Path):
    data = json.loads((run_dir / "test_metrics.json").read_text())
    stu = data["student_test"]
    ema_key = "ema_student_test" if "ema_student_test" in data else "ema_teacher_test"
    ema = data[ema_key]
    return {"student": stu, "ema": ema, "elapsed_seconds": data.get("elapsed_seconds")}


def fmt_row(label: str, m: dict):
    oa = m.get("oa_pct", m.get("pa_pct", float("nan")))
    return (
        f"| {label} | {m['miou_pct']:.2f} | {oa:.2f} | "
        f"{m['nll']:.3f} | {m['brier']:.4f} | {m['ece_pct']:.2f} | "
        f"{m['wrong_ge95_pct']:.2f} | {m['be1_pct']:.2f} | {m['be3_pct']:.2f} | {m['be5_pct']:.2f} |"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Summarize all completed BathyMatch runs in a directory")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Root directory containing run subfolders")
    p.add_argument("--output-dir", type=Path, default=None, help="Where to save bathymatch_summary.{md,json} (defaults to --runs-dir)")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.output_dir or args.runs_dir
    run_dirs = sorted(p.parent for p in args.runs_dir.rglob("test_metrics.json"))
    if not run_dirs:
        print(f"No test_metrics.json files found under {args.runs_dir}")
        return

    records = {}
    for run_dir in run_dirs:
        rel = str(run_dir.relative_to(args.runs_dir))
        records[rel] = extract_row(run_dir)

    lines = ["# BathyMatch Experiment Summary", ""]
    for mode in ("ema", "student"):
        title = "EMA Deployment Weights" if mode == "ema" else "Final-Iteration Weights"
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Run | mIoU (%) | OA (%) | NLL | Brier | ECE (%) | Err95 (%) | BE1 (%) | BE3 (%) | BE5 (%) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rel, rec in records.items():
            lines.append(fmt_row(rel, rec[mode]))
        lines.append("")

    summary_md = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bathymatch_summary.md").write_text(summary_md)
    (out_dir / "bathymatch_summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(summary_md)


if __name__ == "__main__":
    main()
