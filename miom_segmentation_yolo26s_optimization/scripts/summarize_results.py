from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_CSV = REPORT_DIR / "experiment_summary.csv"
OUTPUT_MD = REPORT_DIR / "experiment_summary.md"


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows: list[dict], class_name: str) -> dict:
    for row in rows:
        if row["class_name"] == class_name:
            return row
    raise ValueError(f"class_name '{class_name}' tidak ditemukan")


def main() -> None:
    summary: list[dict] = []
    for report_file in sorted(REPORT_DIR.glob("*.csv")):
        stem = report_file.stem
        if not (stem.endswith("_val") or stem.endswith("_test") or stem.endswith("_tta")):
            continue
        rows = load_rows(report_file)
        all_row = pick(rows, "all")
        miom_row = pick(rows, "miom")
        fetal_row = pick(rows, "fetal")
        summary.append(
            {
                "report": stem,
                "all_mask_map50_95": all_row["mask_map50_95"],
                "miom_mask_map50_95": miom_row["mask_map50_95"],
                "fetal_mask_map50_95": fetal_row["mask_map50_95"],
                "all_mask_precision": all_row["mask_precision"],
                "all_mask_recall": all_row["mask_recall"],
            }
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not summary:
        print("Belum ada file hasil untuk diringkas.")
        return

    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "# Ringkasan Optimasi YOLO26s",
        "",
        "| Report | all mAP50-95 | miom mAP50-95 | fetal mAP50-95 | precision | recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(summary, key=lambda item: float(item["all_mask_map50_95"]), reverse=True):
        lines.append(
            f"| {row['report']} | {float(row['all_mask_map50_95']):.4f} | {float(row['miom_mask_map50_95']):.4f} | {float(row['fetal_mask_map50_95']):.4f} | {float(row['all_mask_precision']):.4f} | {float(row['all_mask_recall']):.4f} |"
        )
    OUTPUT_MD.write_text("\n".join(lines) + "\n")

    print(f"Summary CSV: {OUTPUT_CSV}")
    print(f"Summary MD : {OUTPUT_MD}")


if __name__ == "__main__":
    main()
