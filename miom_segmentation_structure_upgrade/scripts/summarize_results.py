from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_CSV = REPORT_DIR / "experiment_summary.csv"
OUTPUT_MD = REPORT_DIR / "experiment_summary.md"


def load_metric_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick_metric(rows: list[dict], class_name: str) -> dict:
    for row in rows:
        if row["class_name"] == class_name:
            return row
    raise ValueError(f"class_name '{class_name}' tidak ditemukan")


def main() -> None:
    report_files = sorted(REPORT_DIR.glob("*_val.csv"))
    summary: list[dict] = []

    for report_file in report_files:
        rows = load_metric_rows(report_file)
        all_row = pick_metric(rows, "all")
        miom_row = pick_metric(rows, "miom")
        summary.append(
            {
                "experiment": report_file.stem.removesuffix("_val"),
                "val_all_mask_map50_95": all_row["mask_map50_95"],
                "val_all_mask_map50": all_row["mask_map50"],
                "val_all_precision": all_row["mask_precision"],
                "val_all_recall": all_row["mask_recall"],
                "val_miom_mask_map50_95": miom_row["mask_map50_95"],
                "val_miom_mask_map50": miom_row["mask_map50"],
                "val_miom_precision": miom_row["mask_precision"],
                "val_miom_recall": miom_row["mask_recall"],
            }
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if summary:
        with OUTPUT_CSV.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)

        lines = [
            "# Ringkasan Eksperimen Struktur YOLO",
            "",
            "| Experiment | all mAP50-95 | miom mAP50-95 | all precision | all recall |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in sorted(summary, key=lambda item: float(item["val_miom_mask_map50_95"]), reverse=True):
            lines.append(
                f"| {row['experiment']} | {float(row['val_all_mask_map50_95']):.4f} | {float(row['val_miom_mask_map50_95']):.4f} | {float(row['val_all_precision']):.4f} | {float(row['val_all_recall']):.4f} |"
            )
        OUTPUT_MD.write_text("\n".join(lines) + "\n")

        print(f"Summary CSV: {OUTPUT_CSV}")
        print(f"Summary MD : {OUTPUT_MD}")
    else:
        print("Belum ada file *_val.csv untuk diringkas.")


if __name__ == "__main__":
    main()
