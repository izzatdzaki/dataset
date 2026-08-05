from __future__ import annotations

import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT = PROJECT_ROOT / "outputs" / "runs" / "segment"


def probability(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("nilai harus berada di antara 0 dan 1")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training YOLO instance segmentation.")
    parser.add_argument("--data", default="data/yolo_seg/clahe/data.yaml")
    parser.add_argument("--model", default="models/pretrained/yolov8n-seg.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument(
        "--mask-ratio",
        type=int,
        choices=[1, 2, 4, 8],
        default=2,
        help="Rasio downsampling mask. Nilai lebih kecil menghasilkan mask lebih detail.",
    )
    parser.add_argument("--hsv-h", type=probability, default=0.0)
    parser.add_argument("--hsv-s", type=probability, default=0.0)
    parser.add_argument("--hsv-v", type=probability, default=0.2)
    parser.add_argument("--degrees", type=float, default=5.0)
    parser.add_argument("--translate", type=probability, default=0.05)
    parser.add_argument("--scale", type=probability, default=0.25)
    parser.add_argument("--fliplr", type=probability, default=0.5)
    parser.add_argument("--mosaic", type=probability, default=0.3)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--project", default=str(DEFAULT_PROJECT))
    parser.add_argument("--scenario", default="clahe")
    parser.add_argument("--name", default="miom_fetal_seg")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"data.yaml tidak ditemukan: {data_path.resolve()}")
    run_name = args.name
    if args.scenario not in run_name:
        run_name = f"{args.scenario}_{run_name}"
    project_path = Path(args.project).resolve()

    model = YOLO(args.model)
    model.train(
        data=str(data_path.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        mask_ratio=args.mask_ratio,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        project=str(project_path),
        name=run_name,
        seed=args.seed,
        deterministic=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
