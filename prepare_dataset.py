from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit dataset COCO untuk distribusi kelas miom dan fetal."
    )
    parser.add_argument(
        "--dataset-dir",
        default=".",
        help="Root dataset yang berisi folder annotations dan images.",
    )
    parser.add_argument(
        "--annotation-dir",
        default=None,
        help="Override folder annotations. Default: <dataset-dir>/annotations",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Daftar split yang dianalisis.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Simpan hasil audit ke CSV.",
    )
    return parser.parse_args()


def load_coco(path: Path) -> dict:
    return json.loads(path.read_text())


def resolve_annotation_path(dataset_dir: Path, annotation_dir_arg: str | None, split: str) -> Path:
    if annotation_dir_arg:
        annotation_dir = Path(annotation_dir_arg)
        if annotation_dir.is_dir():
            roboflow_candidate = annotation_dir.parent / split / "_annotations.coco.json"
            coco_candidate = annotation_dir / f"{split}.json"
            if coco_candidate.exists():
                return coco_candidate
            if roboflow_candidate.exists():
                return roboflow_candidate
        elif annotation_dir.is_file():
            return annotation_dir

    candidates = [
        dataset_dir / "annotations" / f"{split}.json",
        dataset_dir / split / "_annotations.coco.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def count_by_class(coco: dict) -> tuple[dict[int, str], dict[int, int], dict[int, set[int]]]:
    categories = {
        int(item["id"]): item.get("name", f"class_{item['id']}")
        for item in coco.get("categories", [])
    }
    annotation_count: dict[int, int] = {category_id: 0 for category_id in categories}
    image_ids_by_class: dict[int, set[int]] = {category_id: set() for category_id in categories}

    for annotation in coco.get("annotations", []):
        category_id = int(annotation["category_id"])
        image_id = int(annotation["image_id"])
        annotation_count[category_id] = annotation_count.get(category_id, 0) + 1
        image_ids_by_class.setdefault(category_id, set()).add(image_id)

    return categories, annotation_count, image_ids_by_class


def audit_split(annotation_path: Path, split: str) -> tuple[list[dict], dict]:
    coco = load_coco(annotation_path)
    categories, annotation_count, image_ids_by_class = count_by_class(coco)
    total_images = len(coco.get("images", []))
    total_annotations = len(coco.get("annotations", []))

    rows: list[dict] = []
    for category_id, class_name in sorted(categories.items(), key=lambda item: item[0]):
        rows.append(
            {
                "split": split,
                "class_id": category_id,
                "class_name": class_name,
                "total_images": total_images,
                "images_with_class": len(image_ids_by_class.get(category_id, set())),
                "total_annotations": annotation_count.get(category_id, 0),
            }
        )

    summary = {
        "split": split,
        "total_images": total_images,
        "total_annotations": total_annotations,
        "total_categories": len(categories),
    }
    return rows, summary


def write_csv(rows: list[dict], output_path: Path) -> None:
    if not rows:
        return

    fieldnames = [
        "split",
        "class_id",
        "class_name",
        "total_images",
        "images_with_class",
        "total_annotations",
    ]
    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)

    all_rows: list[dict] = []
    split_summaries: list[dict] = []

    print(f"Dataset root    : {dataset_dir.resolve()}")
    print(
        f"Annotation mode : {'manual' if args.annotation_dir else 'auto-detect'}"
    )

    for split in args.splits:
        annotation_path = resolve_annotation_path(dataset_dir, args.annotation_dir, split)
        if not annotation_path.exists():
            print(f"- {split}: file tidak ditemukan ({annotation_path})")
            continue

        rows, summary = audit_split(annotation_path, split)
        all_rows.extend(rows)
        split_summaries.append(summary)

        print("")
        print(f"[{split}]")
        print(f"Annotation file   : {annotation_path.resolve()}")
        print(f"Total images      : {summary['total_images']}")
        print(f"Total annotations : {summary['total_annotations']}")
        print(f"Total categories  : {summary['total_categories']}")
        for row in rows:
            print(
                f"- {row['class_name']} "
                f"(class_id={row['class_id']}): "
                f"images={row['images_with_class']}, "
                f"annotations={row['total_annotations']}"
            )

    if args.output_csv:
        output_path = Path(args.output_csv)
    else:
        output_path = Path("dataset_audit.csv")

    if all_rows:
        write_csv(all_rows, output_path)
        print("")
        print(f"Hasil CSV        : {output_path.resolve()}")
    else:
        print("")
        print("Tidak ada data audit yang berhasil diproses.")


if __name__ == "__main__":
    main()
