from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = PROJECT_ROOT / "outputs" / "reports"


SUMMARY_FIELDS = [
    "model_label",
    "model_path",
    "device",
    "python_version",
    "ultralytics_version",
    "torch_version",
    "platform",
    "processor",
    "imgsz",
    "threads",
    "warmup_runs",
    "repeat",
    "images",
    "measurements",
    "parameters",
    "model_size_mb",
    "latency_mean_ms",
    "latency_median_ms",
    "latency_std_ms",
    "latency_min_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "latency_max_ms",
    "fps_from_mean_latency",
    "preprocess_mean_ms",
    "inference_mean_ms",
    "postprocess_mean_ms",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark latency beberapa model instance segmentation dengan "
            "input dan konfigurasi yang sama."
        )
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help=(
            "Model yang dibandingkan. Dapat diulang, misalnya "
            "--model YOLOv8=path/best.pt --model YOLO26=path/best.pt"
        ),
    )
    parser.add_argument("--source", required=True, help="Folder atau satu gambar.")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Jumlah thread Torch untuk benchmark CPU.",
    )
    parser.add_argument(
        "--unique-source-only",
        action="store_true",
        help="Gunakan satu varian per sumber Roboflow.",
    )
    parser.add_argument(
        "--output-summary-csv",
        default=str(DEFAULT_REPORTS / "latency_comparison.csv"),
    )
    parser.add_argument(
        "--output-raw-csv",
        default=str(DEFAULT_REPORTS / "latency_per_image.csv"),
    )
    return parser.parse_args()


def parse_models(values: list[str]) -> list[tuple[str, Path]]:
    models: list[tuple[str, Path]] = []
    labels: set[str] = set()
    for value in values:
        if "=" not in value:
            raise SystemExit(f"Format model harus LABEL=PATH: {value}")
        label, path_text = value.split("=", maxsplit=1)
        label = label.strip()
        path = Path(path_text.strip())
        if not label or not path_text.strip():
            raise SystemExit(f"Format model tidak valid: {value}")
        if label in labels:
            raise SystemExit(f"Label model duplikat: {label}")
        if not path.exists():
            raise SystemExit(f"Model tidak ditemukan: {path.resolve()}")
        labels.add(label)
        models.append((label, path))
    return models


def source_key(path: Path) -> str:
    return path.name.split(".rf.", maxsplit=1)[0]


def resolve_images(source: Path, unique_source_only: bool) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = [
            path
            for path in sorted(source.iterdir())
            if path.is_file() and path.suffix.lower() in extensions
        ]
    else:
        raise SystemExit(f"Source tidak ditemukan: {source.resolve()}")

    if unique_source_only:
        selected: dict[str, Path] = {}
        for path in images:
            selected.setdefault(source_key(path), path)
        images = list(selected.values())
    if not images:
        raise SystemExit("Tidak ada gambar yang ditemukan.")
    return images


def synchronize(device: str) -> None:
    if str(device).lower() == "cpu":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def percentile(values: list[float], level: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), level))


def model_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.model.parameters())


def benchmark_model(
    label: str,
    model_path: Path,
    images: list[Path],
    args: argparse.Namespace,
) -> tuple[dict, list[dict]]:
    from ultralytics import YOLO
    import ultralytics
    import torch

    model = YOLO(str(model_path))
    predict_args = {
        "imgsz": args.imgsz,
        "device": args.device,
        "conf": args.conf,
        "retina_masks": True,
        "verbose": False,
    }

    warmup_image = str(images[0])
    for _ in range(max(0, args.warmup_runs)):
        model.predict(source=warmup_image, **predict_args)
    synchronize(args.device)

    raw_rows: list[dict] = []
    end_to_end_values: list[float] = []
    preprocess_values: list[float] = []
    inference_values: list[float] = []
    postprocess_values: list[float] = []

    for repeat_index in range(1, args.repeat + 1):
        for image_index, image_path in enumerate(images, start=1):
            synchronize(args.device)
            start = time.perf_counter_ns()
            results = model.predict(source=str(image_path), **predict_args)
            synchronize(args.device)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000.0

            result = results[0]
            speed = result.speed or {}
            preprocess_ms = float(speed.get("preprocess", 0.0))
            inference_ms = float(speed.get("inference", 0.0))
            postprocess_ms = float(speed.get("postprocess", 0.0))
            instances = 0 if result.masks is None else len(result.masks)

            end_to_end_values.append(elapsed_ms)
            preprocess_values.append(preprocess_ms)
            inference_values.append(inference_ms)
            postprocess_values.append(postprocess_ms)
            raw_rows.append(
                {
                    "model_label": label,
                    "repeat": repeat_index,
                    "image_index": image_index,
                    "image_name": image_path.name,
                    "source_key": source_key(image_path),
                    "instances": instances,
                    "end_to_end_ms": round(elapsed_ms, 6),
                    "preprocess_ms": round(preprocess_ms, 6),
                    "inference_ms": round(inference_ms, 6),
                    "postprocess_ms": round(postprocess_ms, 6),
                }
            )

    mean_latency = statistics.fmean(end_to_end_values)
    summary = {
        "model_label": label,
        "model_path": str(model_path.resolve()),
        "device": args.device,
        "python_version": platform.python_version(),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "imgsz": args.imgsz,
        "threads": (
            args.threads if str(args.device).lower() == "cpu" else None
        ),
        "warmup_runs": args.warmup_runs,
        "repeat": args.repeat,
        "images": len(images),
        "measurements": len(end_to_end_values),
        "parameters": model_parameters(model),
        "model_size_mb": round(model_path.stat().st_size / (1024**2), 3),
        "latency_mean_ms": round(mean_latency, 6),
        "latency_median_ms": round(statistics.median(end_to_end_values), 6),
        "latency_std_ms": round(
            statistics.pstdev(end_to_end_values), 6
        ),
        "latency_min_ms": round(min(end_to_end_values), 6),
        "latency_p90_ms": round(percentile(end_to_end_values, 90), 6),
        "latency_p95_ms": round(percentile(end_to_end_values, 95), 6),
        "latency_max_ms": round(max(end_to_end_values), 6),
        "fps_from_mean_latency": round(1000.0 / mean_latency, 6),
        "preprocess_mean_ms": round(statistics.fmean(preprocess_values), 6),
        "inference_mean_ms": round(statistics.fmean(inference_values), 6),
        "postprocess_mean_ms": round(statistics.fmean(postprocess_values), 6),
    }
    return summary, raw_rows


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat minimal 1.")
    if args.warmup_runs < 0:
        raise SystemExit("--warmup-runs tidak boleh negatif.")
    if args.threads < 1:
        raise SystemExit("--threads minimal 1.")

    import torch

    if str(args.device).lower() == "cpu":
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)

    models = parse_models(args.model)
    images = resolve_images(Path(args.source), args.unique_source_only)
    print(f"Gambar benchmark : {len(images)}")
    print(f"Pengulangan      : {args.repeat}")
    print(f"Device           : {args.device}")

    summaries: list[dict] = []
    raw_rows: list[dict] = []
    for label, model_path in models:
        print(f"Benchmark        : {label} ({model_path})")
        summary, rows = benchmark_model(label, model_path, images, args)
        summaries.append(summary)
        raw_rows.extend(rows)
        print(
            f"- mean={summary['latency_mean_ms']:.3f} ms, "
            f"median={summary['latency_median_ms']:.3f} ms, "
            f"P95={summary['latency_p95_ms']:.3f} ms, "
            f"FPS={summary['fps_from_mean_latency']:.2f}"
        )

    raw_fields = list(raw_rows[0].keys())
    write_csv(Path(args.output_summary_csv), summaries, SUMMARY_FIELDS)
    write_csv(Path(args.output_raw_csv), raw_rows, raw_fields)
    print(f"Summary CSV      : {Path(args.output_summary_csv).resolve()}")
    print(f"Raw CSV          : {Path(args.output_raw_csv).resolve()}")


if __name__ == "__main__":
    main()
