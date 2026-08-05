from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


SCENARIOS = ("baseline", "clahe", "clahe_lee")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocessing ringan citra USG tanpa mengubah geometri polygon."
    )
    parser.add_argument("--dataset-dir", default="data/grouped_coco")
    parser.add_argument("--output-dir", default="data/preprocessed")
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--lee-window", type=int, default=3)
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--clahe-grid", type=int, default=8)
    return parser.parse_args()


def lee_filter(image, cv2, np, window_size: int):
    image_float = image.astype(np.float32)
    local_mean = cv2.blur(image_float, (window_size, window_size))
    local_sq_mean = cv2.blur(image_float * image_float, (window_size, window_size))
    local_variance = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    noise_variance = float(np.mean(local_variance))
    weights = local_variance / (local_variance + noise_variance + 1e-8)
    filtered = local_mean + weights * (image_float - local_mean)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def process_image(image, scenario: str, args, cv2, np):
    result = image
    if scenario == "clahe_lee":
        result = lee_filter(result, cv2, np, args.lee_window)
    if scenario in {"clahe", "clahe_lee"}:
        clahe = cv2.createCLAHE(
            clipLimit=args.clahe_clip,
            tileGridSize=(args.clahe_grid, args.clahe_grid),
        )
        result = clahe.apply(result)
    return result


def main() -> None:
    args = parse_args()
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    dataset_dir = Path(args.dataset_dir)
    output_root = Path(args.output_dir) / args.scenario
    if output_root.exists():
        raise FileExistsError(f"Output sudah ada: {output_root}")
    (output_root / "annotations").mkdir(parents=True)

    metadata = {
        "scenario": args.scenario,
        "grayscale": True,
        "clahe_clip": args.clahe_clip if "clahe" in args.scenario else None,
        "clahe_grid": args.clahe_grid if "clahe" in args.scenario else None,
        "lee_window": args.lee_window if args.scenario == "clahe_lee" else None,
        "geometry_changed": False,
    }
    (output_root / "preprocessing.json").write_text(
        json.dumps(metadata, indent=2)
    )

    for split in ("train", "val", "test"):
        shutil.copy2(
            dataset_dir / "annotations" / f"{split}.json",
            output_root / "annotations" / f"{split}.json",
        )
        input_dir = dataset_dir / "images" / split
        output_dir = output_root / "images" / split
        output_dir.mkdir(parents=True)
        count = 0
        for image_path in sorted(input_dir.iterdir()):
            if not image_path.is_file():
                continue
            with Image.open(image_path) as source_image:
                image = np.asarray(
                    ImageOps.exif_transpose(source_image).convert("L")
                )
            processed = process_image(image, args.scenario, args, cv2, np)
            Image.fromarray(processed, mode="L").save(
                output_dir / image_path.name,
                quality=95,
                subsampling=0,
            )
            count += 1
        print(f"{args.scenario}/{split}: {count} gambar")
    print(f"Output: {output_root.resolve()}")


if __name__ == "__main__":
    main()
