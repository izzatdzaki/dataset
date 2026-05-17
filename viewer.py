from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

# Aman untuk environment tanpa display.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as path_effects
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {
    0: "miom",
    1: "fetal",
}
CLASS_COLORS = {
    "miom": "#ffff00",
    "fetal": "#00ffff",
}
FILENAME_KEYWORDS = {
    "miom": ["miom"],
    "fetal": ["fetal", "fetus"],
}


def infer_class_from_filename(image_path: Path) -> str:
    name = image_path.stem.lower()
    for class_name, keywords in FILENAME_KEYWORDS.items():
        if any(keyword in name for keyword in keywords):
            return class_name
    return "unknown"


def list_images(image_dir: Path, target_class: str | None = None) -> list[Path]:
    if not image_dir.exists():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan: {image_dir.resolve()}")

    image_paths = sorted(
        [path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    )
    if target_class is None:
        return image_paths

    return [path for path in image_paths if infer_class_from_filename(path) == target_class]


def resolve_image_dir(dataset_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "images" / split,
        dataset_dir / split,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_yolo_labels(label_path: Path, image_width: int, image_height: int) -> list[dict]:
    boxes = []
    if not label_path.exists():
        return boxes

    for raw_line in label_path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 5:
            continue

        class_id = int(float(parts[0]))
        x_center = float(parts[1]) * image_width
        y_center = float(parts[2]) * image_height
        width = float(parts[3]) * image_width
        height = float(parts[4]) * image_height
        x_min = x_center - (width / 2)
        y_min = y_center - (height / 2)

        boxes.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES.get(class_id, f"class_{class_id}"),
                "x_min": x_min,
                "y_min": y_min,
                "width": width,
                "height": height,
            }
        )

    return boxes


def load_coco_annotations(annotation_json_path: Path) -> dict[str, list[dict]]:
    payload = json.loads(annotation_json_path.read_text())
    categories = {
        item["id"]: item.get("name", f"class_{item['id']}")
        for item in payload.get("categories", [])
    }
    images_by_id = {
        item["id"]: item.get("file_name")
        for item in payload.get("images", [])
    }

    boxes_by_filename: dict[str, list[dict]] = {}
    for item in payload.get("annotations", []):
        file_name = images_by_id.get(item.get("image_id"))
        bbox = item.get("bbox", [])
        if not file_name or len(bbox) < 4:
            continue

        class_name = categories.get(item.get("category_id"), f"class_{item.get('category_id')}")
        box = {
            "class_id": item.get("category_id"),
            "class_name": class_name,
            "x_min": float(bbox[0]),
            "y_min": float(bbox[1]),
            "width": float(bbox[2]),
            "height": float(bbox[3]),
            "segmentation": item.get("segmentation", []),
        }
        boxes_by_filename.setdefault(file_name, []).append(box)

    return boxes_by_filename


def resolve_annotation_source(dataset_dir: Path, split: str, label_dir_arg: str | None):
    if label_dir_arg:
        user_path = Path(label_dir_arg)
        if user_path.is_file():
            return user_path
        if user_path.is_dir():
            json_candidate = user_path / f"{split}.json"
            if json_candidate.exists():
                return json_candidate
            return user_path

    candidates = [
        dataset_dir / "labels" / split,
        dataset_dir / split / "_annotations.coco.json",
        dataset_dir / "annotations" / f"{split}.json",
        dataset_dir / "annotations" / split,
        dataset_dir / "labels",
        dataset_dir / "annotations",
    ]
    return next((path for path in candidates if path.exists()), None)


def get_boxes_for_image(
    image_path: Path,
    annotation_source,
    coco_annotations: dict[str, list[dict]] | None,
    image_width: int,
    image_height: int,
) -> list[dict]:
    if annotation_source is None:
        return []

    if isinstance(annotation_source, Path) and annotation_source.is_file():
        if annotation_source.suffix.lower() == ".json":
            return (coco_annotations or {}).get(image_path.name, [])
        return []

    if isinstance(annotation_source, Path) and annotation_source.is_dir():
        label_path = annotation_source / f"{image_path.stem}.txt"
        return load_yolo_labels(label_path, image_width, image_height)

    return []


def draw_boxes(
    ax,
    image_path: Path,
    annotation_source,
    coco_annotations: dict[str, list[dict]] | None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    ax.imshow(image)
    ax.set_title(image_path.name, fontsize=10)
    ax.axis("off")

    boxes = get_boxes_for_image(
        image_path,
        annotation_source,
        coco_annotations,
        width,
        height,
    )

    if not boxes:
        inferred = infer_class_from_filename(image_path)
        color = CLASS_COLORS.get(inferred, "yellow")
        ax.text(
            8,
            18,
            inferred,
            color="white",
            fontsize=9,
            bbox=dict(facecolor=color, alpha=0.8, pad=2, edgecolor="none"),
        )
        return

    for box in boxes:
        color = CLASS_COLORS.get(box["class_name"], "yellow")
        segmentation = box.get("segmentation", [])

        if segmentation:
            for segment in segmentation:
                if len(segment) < 6:
                    continue
                points = [
                    (float(segment[i]), float(segment[i + 1]))
                    for i in range(0, len(segment), 2)
                ]
                polygon = patches.Polygon(
                    points,
                    closed=True,
                    linewidth=4,
                    edgecolor=color,
                    facecolor="none",
                    alpha=1.0,
                    joinstyle="round",
                )
                polygon.set_path_effects(
                    [
                        path_effects.Stroke(linewidth=7, foreground="black"),
                        path_effects.Stroke(linewidth=5, foreground="white"),
                        path_effects.Normal(),
                    ]
                )
                ax.add_patch(polygon)
                xs = [point[0] for point in points]
                ys = [point[1] for point in points]
                ax.scatter(
                    xs,
                    ys,
                    s=12,
                    c=color,
                    edgecolors="black",
                    linewidths=0.5,
                    zorder=3,
                )
            text_x = box["x_min"]
            text_y = max(0, box["y_min"] - 4)
        else:
            text_x = box["x_min"]
            text_y = max(0, box["y_min"] - 4)

        ax.text(
            text_x,
            text_y,
            box["class_name"],
            color="white",
            fontsize=9,
            bbox=dict(facecolor="black", alpha=0.9, pad=2, edgecolor=color, linewidth=1.5),
        )


def summarize_images(
    image_paths: list[Path],
    annotation_source,
    coco_annotations: dict[str, list[dict]] | None,
) -> dict[str, int]:
    summary: dict[str, int] = {}

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        boxes = get_boxes_for_image(
            image_path,
            annotation_source,
            coco_annotations,
            width,
            height,
        )

        if not boxes:
            class_name = infer_class_from_filename(image_path)
            summary[class_name] = summary.get(class_name, 0) + 1
            continue

        for box in boxes:
            class_name = box["class_name"]
            summary[class_name] = summary.get(class_name, 0) + 1

    return summary


def build_gallery(
    image_paths: list[Path],
    annotation_source,
    coco_annotations: dict[str, list[dict]] | None,
    columns: int,
    figsize_per_image: int,
):
    rows = math.ceil(len(image_paths) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * figsize_per_image, rows * figsize_per_image),
    )
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax in axes:
        ax.axis("off")

    for index, image_path in enumerate(image_paths):
        draw_boxes(axes[index], image_path, annotation_source, coco_annotations)

    plt.tight_layout()
    return fig


def save_summary_csv(summary: dict[str, int], output_path: Path) -> None:
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["class_name", "total"])
        for class_name, total in sorted(summary.items()):
            writer.writerow([class_name, total])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lihat gambar dataset miom/fetal tanpa Jupyter."
    )
    parser.add_argument("--dataset-dir", default=".", help="Root dataset.")
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "valid", "test"],
        help="Split dataset yang dipakai.",
    )
    parser.add_argument(
        "--target-class",
        default="all",
        choices=["all", "miom", "fetal"],
        help="Filter gambar berdasarkan kelas.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=9,
        help="Jumlah gambar yang dimasukkan ke preview.",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=3,
        help="Jumlah kolom preview.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Nama file output PNG. Default dibuat otomatis.",
    )
    parser.add_argument(
        "--label-dir",
        default=None,
        help="Override folder label YOLO. Default: labels/<split> jika ada.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=None,
        help="Pilih 1 gambar berdasarkan index setelah filter diterapkan.",
    )
    parser.add_argument(
        "--image-name",
        default=None,
        help="Pilih 1 gambar berdasarkan nama file persis.",
    )
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Simpan ringkasan kelas ke file CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    image_dir = resolve_image_dir(dataset_dir, args.split)
    annotation_source = resolve_annotation_source(dataset_dir, args.split, args.label_dir)
    coco_annotations = None
    if isinstance(annotation_source, Path) and annotation_source.is_file():
        if annotation_source.suffix.lower() == ".json":
            coco_annotations = load_coco_annotations(annotation_source)

    target_class = None if args.target_class == "all" else args.target_class
    image_paths = list_images(image_dir, target_class=target_class)

    print(f"Split aktif   : {args.split}")
    print(f"Folder gambar : {image_dir.resolve()}")
    print(
        f"Folder label  : {annotation_source.resolve() if annotation_source else 'tidak ditemukan'}"
    )
    print(f"Filter kelas  : {target_class if target_class else 'semua'}")
    print(f"Jumlah gambar : {len(image_paths)}")

    if not image_paths:
        print("Tidak ada gambar untuk diproses.")
        return

    summary = summarize_images(image_paths, annotation_source, coco_annotations)
    print("Ringkasan:")
    for class_name, total in sorted(summary.items()):
        print(f"- {class_name}: {total}")

    if args.summary_csv:
        summary_csv_path = Path(args.summary_csv)
        save_summary_csv(summary, summary_csv_path)
        print(f"Ringkasan CSV : {summary_csv_path.resolve()}")

    preview_images = image_paths[: max(1, args.limit)]

    if args.image_name:
        selected = [path for path in image_paths if path.name == args.image_name]
        if not selected:
            print(f"Gambar tidak ditemukan: {args.image_name}")
            return
        preview_images = selected[:1]
    elif args.index is not None:
        if args.index < 0 or args.index >= len(image_paths):
            print(f"Index di luar batas: {args.index}")
            return
        preview_images = [image_paths[args.index]]

    figure = build_gallery(
        preview_images,
        annotation_source=annotation_source,
        coco_annotations=coco_annotations,
        columns=max(1, args.columns),
        figsize_per_image=4,
    )

    if args.output:
        output_path = Path(args.output)
    else:
        class_suffix = target_class if target_class else "all"
        output_path = Path(f"preview_{args.split}_{class_suffix}.png")

    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Preview disimpan ke: {output_path.resolve()}")


if __name__ == "__main__":
    main()
