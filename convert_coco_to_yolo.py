from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Konversi dataset COCO ke format YOLO detection untuk Ultralytics YOLOv8."
    )
    parser.add_argument(
        "--dataset-dir",
        default="resplit_dataset",
        help="Root dataset input yang berisi images/<split> dan annotations/<split>.json",
    )
    parser.add_argument(
        "--output-dir",
        default="yolo_dataset",
        help="Root dataset output format YOLO.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Split yang dikonversi.",
    )
    parser.add_argument(
        "--dataset-name",
        default="miom_fetal_yolo",
        help="Nama dataset untuk data.yaml.",
    )
    return parser.parse_args()


def load_coco(path: Path) -> dict:
    return json.loads(path.read_text())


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


def build_class_mapping(categories: list[dict]) -> tuple[dict[int, int], list[str]]:
    ordered = sorted(categories, key=lambda item: int(item["id"]))
    coco_to_yolo = {}
    names = []
    for yolo_id, category in enumerate(ordered):
        coco_id = int(category["id"])
        coco_to_yolo[coco_id] = yolo_id
        names.append(str(category.get("name", f"class_{coco_id}")))
    return coco_to_yolo, names


def convert_bbox_to_yolo(bbox: list[float], image_width: float, image_height: float) -> tuple[float, float, float, float]:
    x_min, y_min, width, height = bbox
    x_center = (x_min + width / 2.0) / image_width
    y_center = (y_min + height / 2.0) / image_height
    norm_width = width / image_width
    norm_height = height / image_height
    return x_center, y_center, norm_width, norm_height


def write_label_file(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(rows)
    if content:
        content += "\n"
    path.write_text(content)


def copy_images(image_dir: Path, output_image_dir: Path) -> int:
    output_image_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue
        if image_path.name == "_annotations.coco.json":
            continue
        shutil.copy2(image_path, output_image_dir / image_path.name)
        count += 1
    return count


def convert_split(dataset_dir: Path, output_dir: Path, split: str) -> tuple[int, int, list[str]]:
    annotation_path = resolve_annotation_file(dataset_dir, split)
    image_dir = resolve_image_dir(dataset_dir, split)

    payload = load_coco(annotation_path)
    coco_to_yolo, class_names = build_class_mapping(payload.get("categories", []))

    images = payload.get("images", [])
    annotations = payload.get("annotations", [])
    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in annotations:
        annotations_by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

    output_image_dir = output_dir / "images" / split
    output_label_dir = output_dir / "labels" / split
    copied_images = copy_images(image_dir, output_image_dir)

    for image in images:
        image_id = int(image["id"])
        file_name = str(image["file_name"])
        width = float(image["width"])
        height = float(image["height"])
        label_rows = []

        for annotation in annotations_by_image.get(image_id, []):
            coco_class_id = int(annotation["category_id"])
            yolo_class_id = coco_to_yolo[coco_class_id]
            bbox = annotation.get("bbox", [])
            if len(bbox) < 4:
                continue
            x_center, y_center, norm_width, norm_height = convert_bbox_to_yolo(bbox, width, height)
            label_rows.append(
                f"{yolo_class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}"
            )

        label_path = output_label_dir / f"{Path(file_name).stem}.txt"
        write_label_file(label_path, label_rows)

    return copied_images, len(annotations), class_names


def write_data_yaml(output_dir: Path, dataset_name: str, class_names: list[str]) -> Path:
    yaml_path = output_dir / "data.yaml"
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(class_names)}",
        f"names: {class_names}",
        "",
        f"# dataset: {dataset_name}",
    ]
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)

    print(f"Dataset input : {dataset_dir.resolve()}")
    print(f"Output dir    : {output_dir.resolve()}")
    print(f"Splits        : {', '.join(args.splits)}")

    shared_class_names: list[str] | None = None
    for split in args.splits:
        copied_images, total_annotations, class_names = convert_split(dataset_dir, output_dir, split)
        if shared_class_names is None:
            shared_class_names = class_names
        print(
            f"- {split}: images={copied_images}, annotations={total_annotations}, classes={class_names}"
        )

    yaml_path = write_data_yaml(output_dir, args.dataset_name, shared_class_names or [])
    print(f"data.yaml     : {yaml_path.resolve()}")
    print("Selesai.")


if __name__ == "__main__":
    main()
