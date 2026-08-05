from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Konversi poligon COCO ke format YOLO instance segmentation."
    )
    parser.add_argument("--dataset-dir", default="data/preprocessed/full")
    parser.add_argument("--output-dir", default="data/yolo_seg/full")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--dataset-name", default="miom_fetal_seg")
    return parser.parse_args()


def class_mapping(categories: list[dict]) -> tuple[dict[int, int], list[str]]:
    ordered = sorted(categories, key=lambda category: int(category["id"]))
    mapping = {
        int(category["id"]): yolo_id
        for yolo_id, category in enumerate(ordered)
    }
    names = [
        str(category.get("name", f"class_{category['id']}"))
        for category in ordered
    ]
    return mapping, names


def polygon_row(
    yolo_class_id: int,
    polygon: list[float],
    width: float,
    height: float,
) -> str:
    if len(polygon) < 6 or len(polygon) % 2:
        raise ValueError("Poligon COCO minimal memiliki tiga titik.")
    normalized: list[str] = []
    for x, y in zip(polygon[::2], polygon[1::2]):
        nx = min(max(float(x) / width, 0.0), 1.0)
        ny = min(max(float(y) / height, 0.0), 1.0)
        normalized.extend((f"{nx:.6f}", f"{ny:.6f}"))
    return " ".join((str(yolo_class_id), *normalized))


def convert_split(
    dataset_dir: Path,
    output_dir: Path,
    split: str,
) -> tuple[int, int, list[str]]:
    payload = json.loads(
        (dataset_dir / "annotations" / f"{split}.json").read_text()
    )
    mapping, names = class_mapping(payload.get("categories", []))
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in payload.get("annotations", []):
        annotations_by_image[int(annotation["image_id"])].append(annotation)

    input_images = dataset_dir / "images" / split
    output_images = output_dir / "images" / split
    output_labels = output_dir / "labels" / split
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    polygon_count = 0

    for image in payload.get("images", []):
        image_id = int(image["id"])
        file_name = str(image["file_name"])
        source = input_images / file_name
        if not source.exists():
            raise FileNotFoundError(source)
        shutil.copy2(source, output_images / file_name)

        rows: list[str] = []
        for annotation in annotations_by_image.get(image_id, []):
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list):
                raise ValueError(
                    f"RLE belum didukung untuk {file_name}; gunakan poligon COCO."
                )
            yolo_class_id = mapping[int(annotation["category_id"])]
            for polygon in segmentation:
                rows.append(
                    polygon_row(
                        yolo_class_id,
                        polygon,
                        float(image["width"]),
                        float(image["height"]),
                    )
                )
                polygon_count += 1

        label_path = output_labels / f"{Path(file_name).stem}.txt"
        label_path.write_text("\n".join(rows) + ("\n" if rows else ""))

    return len(payload.get("images", [])), polygon_count, names


def write_yaml(output_dir: Path, dataset_name: str, names: list[str]) -> None:
    lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(names)}",
        f"names: {names}",
        "",
        f"# dataset: {dataset_name}",
        "# task: instance segmentation",
    ]
    (output_dir / "data.yaml").write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    shared_names: list[str] | None = None

    for split in args.splits:
        images, polygons, names = convert_split(dataset_dir, output_dir, split)
        if shared_names is None:
            shared_names = names
        elif shared_names != names:
            raise ValueError("Urutan kelas berbeda antar-split.")
        print(f"{split}: images={images}, polygons={polygons}, classes={names}")

    write_yaml(output_dir, args.dataset_name, shared_names or [])
    print(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
