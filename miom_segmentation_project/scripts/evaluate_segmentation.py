from __future__ import annotations

import argparse
import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = PROJECT_ROOT / "outputs" / "runs" / "segment_eval"
DEFAULT_METRICS = PROJECT_ROOT / "outputs" / "reports" / "test_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluasi model segmentasi pada validation atau test set."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default=str(DEFAULT_PROJECT))
    parser.add_argument("--name", default="test")
    parser.add_argument("--output-csv", default=str(DEFAULT_METRICS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    model = YOLO(args.model)
    project_path = Path(args.project).resolve()
    metrics = model.val(
        data=str(Path(args.data).resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_path),
        name=args.name,
        plots=True,
    )

    names = metrics.names
    mask = metrics.seg
    rows: list[dict] = []
    for class_id, class_name in names.items():
        result = mask.class_result(int(class_id))
        rows.append(
            {
                "split": args.split,
                "class_id": int(class_id),
                "class_name": class_name,
                "mask_precision": float(result[0]),
                "mask_recall": float(result[1]),
                "mask_map50": float(result[2]),
                "mask_map50_95": float(result[3]),
            }
        )
    rows.append(
        {
            "split": args.split,
            "class_id": "all",
            "class_name": "all",
            "mask_precision": float(mask.mp),
            "mask_recall": float(mask.mr),
            "mask_map50": float(mask.map50),
            "mask_map50_95": float(mask.map),
        }
    )

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrik disimpan: {output_path.resolve()}")


if __name__ == "__main__":
    main()
