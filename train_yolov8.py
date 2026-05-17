from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training YOLOv8 untuk deteksi multi-class miom dan fetal."
    )
    parser.add_argument(
        "--data",
        default="yolo_dataset/data.yaml",
        help="Path ke data.yaml format YOLO.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Model checkpoint awal Ultralytics.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Jumlah epoch training.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Ukuran input gambar.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size training.",
    )
    parser.add_argument(
        "--project",
        default="runs_yolov8",
        help="Folder project hasil training.",
    )
    parser.add_argument(
        "--name",
        default="miom_fetal_baseline",
        help="Nama eksperimen.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device training, misalnya cpu, 0, atau 0,1",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Jumlah worker dataloader.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--optimizer",
        default="auto",
        help="Optimizer Ultralytics. Contoh: auto, SGD, Adam, AdamW.",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Learning rate awal.",
    )
    parser.add_argument(
        "--scenario",
        default="baseline",
        help="Label skenario penelitian untuk penamaan eksperimen.",
    )
    return parser.parse_args()


def require_ultralytics():
    try:
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Dependency belum lengkap. Install dulu dengan: "
            "`python3 -m pip install ultralytics`"
        ) from exc


def main() -> None:
    args = parse_args()
    require_ultralytics()
    from ultralytics import YOLO

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"data.yaml tidak ditemukan: {data_path.resolve()}")

    run_name = args.name
    if args.scenario and args.scenario not in run_name:
        run_name = f"{args.scenario}_{run_name}"

    print(f"Data YAML   : {data_path.resolve()}")
    print(f"Model awal  : {args.model}")
    print(f"Epochs      : {args.epochs}")
    print(f"Image size  : {args.imgsz}")
    print(f"Batch size  : {args.batch}")
    print(f"Device      : {args.device}")
    print(f"Project dir : {Path(args.project).resolve()}")
    print(f"Run name    : {run_name}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=run_name,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
    )


if __name__ == "__main__":
    main()
