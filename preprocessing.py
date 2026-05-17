from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocessing dataset ultrasound untuk eksperimen miom/fetal."
    )
    parser.add_argument(
        "--dataset-dir",
        default="resplit_dataset",
        help="Root dataset input. Default: resplit_dataset",
    )
    parser.add_argument(
        "--output-dir",
        default="preprocessed_dataset",
        help="Root folder output preprocessing.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Split yang diproses.",
    )
    parser.add_argument(
        "--scenario",
        choices=[
            "baseline",
            "lee",
            "bilateral",
            "closing",
            "lee_bilateral",
            "full",
        ],
        default="full",
        help="Skenario preprocessing sesuai rancangan penelitian.",
    )
    parser.add_argument(
        "--lee-window",
        type=int,
        default=7,
        help="Ukuran window Lee filter.",
    )
    parser.add_argument(
        "--bilateral-d",
        type=int,
        default=9,
        help="Diameter pixel neighborhood untuk bilateral filter.",
    )
    parser.add_argument(
        "--bilateral-sigma-color",
        type=float,
        default=75.0,
        help="Sigma color untuk bilateral filter.",
    )
    parser.add_argument(
        "--bilateral-sigma-space",
        type=float,
        default=75.0,
        help="Sigma space untuk bilateral filter.",
    )
    parser.add_argument(
        "--closing-kernel",
        type=int,
        default=5,
        help="Ukuran kernel morphological closing.",
    )
    return parser.parse_args()


def resolve_image_dir(dataset_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "images" / split,
        dataset_dir / split,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_annotation_file(dataset_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "annotations" / f"{split}.json",
        dataset_dir / split / "_annotations.coco.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def require_dependencies():
    try:
        import cv2  # noqa: F401
        import numpy as np  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Dependency belum lengkap. Install dulu dengan: "
            "`python3 -m pip install opencv-python numpy pillow`"
        ) from exc


def load_modules():
    import cv2
    import numpy as np
    from PIL import Image

    return cv2, np, Image


def lee_filter(image, cv2, np, window_size: int):
    image = image.astype(np.float32)
    local_mean = cv2.blur(image, (window_size, window_size))
    local_sq_mean = cv2.blur(image * image, (window_size, window_size))
    local_variance = local_sq_mean - (local_mean * local_mean)
    noise_variance = float(np.mean(local_variance))
    weights = local_variance / (local_variance + noise_variance + 1e-8)
    filtered = local_mean + weights * (image - local_mean)
    return np.clip(filtered, 0, 255).astype(np.uint8)


def bilateral_filter(image, cv2, d: int, sigma_color: float, sigma_space: float):
    return cv2.bilateralFilter(
        image,
        d=d,
        sigmaColor=sigma_color,
        sigmaSpace=sigma_space,
    )


def morphological_closing(image, cv2, kernel_size: int):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def apply_scenario(
    image_array,
    scenario: str,
    cv2,
    np,
    lee_window: int,
    bilateral_d: int,
    bilateral_sigma_color: float,
    bilateral_sigma_space: float,
    closing_kernel: int,
):
    result = image_array

    if scenario == "baseline":
        return result

    if scenario in {"lee", "lee_bilateral", "full"}:
        result = lee_filter(result, cv2, np, lee_window)

    if scenario in {"bilateral", "lee_bilateral", "full"}:
        result = bilateral_filter(
            result,
            cv2,
            d=bilateral_d,
            sigma_color=bilateral_sigma_color,
            sigma_space=bilateral_sigma_space,
        )

    if scenario in {"closing", "full"}:
        result = morphological_closing(result, cv2, kernel_size=closing_kernel)

    return result


def preprocess_image(
    image_path: Path,
    output_path: Path,
    scenario: str,
    cv2,
    np,
    Image,
    lee_window: int,
    bilateral_d: int,
    bilateral_sigma_color: float,
    bilateral_sigma_space: float,
    closing_kernel: int,
):
    image = Image.open(image_path).convert("L")
    image_array = np.array(image)
    processed = apply_scenario(
        image_array=image_array,
        scenario=scenario,
        cv2=cv2,
        np=np,
        lee_window=lee_window,
        bilateral_d=bilateral_d,
        bilateral_sigma_color=bilateral_sigma_color,
        bilateral_sigma_space=bilateral_sigma_space,
        closing_kernel=closing_kernel,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(processed).save(output_path)


def copy_annotations(dataset_dir: Path, output_annotation_dir: Path, splits: list[str]) -> None:
    output_annotation_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        source = resolve_annotation_file(dataset_dir, split)
        if source.exists():
            shutil.copy2(source, output_annotation_dir / f"{split}.json")


def process_split(
    input_image_dir: Path,
    output_image_dir: Path,
    scenario: str,
    cv2,
    np,
    Image,
    lee_window: int,
    bilateral_d: int,
    bilateral_sigma_color: float,
    bilateral_sigma_space: float,
    closing_kernel: int,
) -> int:
    count = 0
    for image_path in sorted(input_image_dir.iterdir()):
        if not image_path.is_file():
            continue
        preprocess_image(
            image_path=image_path,
            output_path=output_image_dir / image_path.name,
            scenario=scenario,
            cv2=cv2,
            np=np,
            Image=Image,
            lee_window=lee_window,
            bilateral_d=bilateral_d,
            bilateral_sigma_color=bilateral_sigma_color,
            bilateral_sigma_space=bilateral_sigma_space,
            closing_kernel=closing_kernel,
        )
        count += 1
    return count


def main() -> None:
    args = parse_args()
    require_dependencies()
    cv2, np, Image = load_modules()

    dataset_dir = Path(args.dataset_dir)
    output_root = Path(args.output_dir) / args.scenario
    output_annotation_dir = output_root / "annotations"
    output_images_root = output_root / "images"

    print(f"Dataset input   : {dataset_dir.resolve()}")
    print(f"Output root     : {output_root.resolve()}")
    print(f"Skenario        : {args.scenario}")

    copy_annotations(dataset_dir, output_annotation_dir, args.splits)

    for split in args.splits:
        input_image_dir = resolve_image_dir(dataset_dir, split)
        output_image_dir = output_images_root / split
        if not input_image_dir.exists():
            print(f"- {split}: folder tidak ditemukan ({input_image_dir})")
            continue

        total = process_split(
            input_image_dir=input_image_dir,
            output_image_dir=output_image_dir,
            scenario=args.scenario,
            cv2=cv2,
            np=np,
            Image=Image,
            lee_window=args.lee_window,
            bilateral_d=args.bilateral_d,
            bilateral_sigma_color=args.bilateral_sigma_color,
            bilateral_sigma_space=args.bilateral_sigma_space,
            closing_kernel=args.closing_kernel,
        )
        print(f"- {split}: {total} gambar diproses")

    print("Selesai.")


if __name__ == "__main__":
    main()
