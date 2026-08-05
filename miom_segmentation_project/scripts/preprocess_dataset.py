from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SCENARIOS = (
    "baseline",
    "lee",
    "bilateral",
    "closing",
    "lee_bilateral",
    "full",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocessing citra tanpa mengubah geometri poligon segmentasi."
    )
    parser.add_argument("--dataset-dir", default="data/coco_grouped")
    parser.add_argument("--output-dir", default="data/preprocessed")
    parser.add_argument("--scenario", choices=SCENARIOS, default="full")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--lee-window", type=int, default=7)
    parser.add_argument("--bilateral-d", type=int, default=9)
    parser.add_argument("--bilateral-sigma-color", type=float, default=75.0)
    parser.add_argument("--bilateral-sigma-space", type=float, default=75.0)
    parser.add_argument("--closing-kernel", type=int, default=5)
    return parser.parse_args()


def lee_filter(image, cv2, np, window_size: int):
    image_float = image.astype(np.float32)
    local_mean = cv2.blur(image_float, (window_size, window_size))
    local_sq_mean = cv2.blur(image_float * image_float, (window_size, window_size))
    local_variance = local_sq_mean - local_mean * local_mean
    noise_variance = float(np.mean(local_variance))
    weights = local_variance / (local_variance + noise_variance + 1e-8)
    filtered = local_mean + weights * (image_float - local_mean)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def apply_scenario(image, scenario: str, args, cv2, np):
    result = image
    if scenario in {"lee", "lee_bilateral", "full"}:
        result = lee_filter(result, cv2, np, args.lee_window)
    if scenario in {"bilateral", "lee_bilateral", "full"}:
        result = cv2.bilateralFilter(
            result,
            d=args.bilateral_d,
            sigmaColor=args.bilateral_sigma_color,
            sigmaSpace=args.bilateral_sigma_space,
        )
    if scenario in {"closing", "full"}:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (args.closing_kernel, args.closing_kernel),
        )
        result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    return result


def main() -> None:
    args = parse_args()
    import cv2
    import numpy as np
    from PIL import Image

    dataset_dir = Path(args.dataset_dir)
    output_root = Path(args.output_dir) / args.scenario
    (output_root / "annotations").mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        annotation = dataset_dir / "annotations" / f"{split}.json"
        if not annotation.exists():
            raise FileNotFoundError(annotation)
        shutil.copy2(annotation, output_root / "annotations" / f"{split}.json")

        input_dir = dataset_dir / "images" / split
        output_dir = output_root / "images" / split
        output_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for image_path in sorted(input_dir.iterdir()):
            if not image_path.is_file():
                continue
            image = np.asarray(Image.open(image_path).convert("L"))
            processed = apply_scenario(image, args.scenario, args, cv2, np)
            Image.fromarray(processed).save(output_dir / image_path.name)
            count += 1
        print(f"{split}: {count} gambar")

    print(f"Output: {output_root.resolve()}")


if __name__ == "__main__":
    main()
