from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membagi ulang dataset COCO miom/fetal ke train/val/test yang lebih representatif."
    )
    parser.add_argument(
        "--dataset-dir",
        default=".",
        help="Root dataset yang berisi folder images dan annotations.",
    )
    parser.add_argument(
        "--source-splits",
        nargs="+",
        default=None,
        help="Split sumber yang digabung sebelum di-split ulang. Default: auto-detect.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Proporsi data train.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Proporsi data val.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Proporsi data test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed random agar hasil split reproducible.",
    )
    parser.add_argument(
        "--output-dir",
        default="resplit_dataset",
        help="Folder output untuk hasil split baru.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def discover_splits(dataset_dir: Path) -> list[str]:
    splits = []
    for child in sorted(dataset_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "_annotations.coco.json").exists():
            splits.append(child.name)
        elif (dataset_dir / "annotations" / f"{child.name}.json").exists():
            splits.append(child.name)
    return splits


def resolve_annotation_file(dataset_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "annotations" / f"{split}.json",
        dataset_dir / split / "_annotations.coco.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_image_dir(dataset_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "images" / split,
        dataset_dir / split,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def merge_coco(dataset_dir: Path, source_splits: list[str]) -> dict:
    merged_images = []
    merged_annotations = []
    categories = None
    next_image_id = 0
    next_annotation_id = 0

    for split in source_splits:
        annotation_path = resolve_annotation_file(dataset_dir, split)
        payload = load_json(annotation_path)

        if categories is None:
            categories = payload.get("categories", [])

        image_id_map = {}
        for image in payload.get("images", []):
            new_image = dict(image)
            old_id = image["id"]
            new_image["id"] = next_image_id
            image_id_map[old_id] = next_image_id
            merged_images.append(new_image)
            next_image_id += 1

        for annotation in payload.get("annotations", []):
            new_annotation = dict(annotation)
            new_annotation["id"] = next_annotation_id
            new_annotation["image_id"] = image_id_map[annotation["image_id"]]
            merged_annotations.append(new_annotation)
            next_annotation_id += 1

    return {
        "info": {"description": "Merged COCO dataset before resplit"},
        "licenses": [],
        "images": merged_images,
        "annotations": merged_annotations,
        "categories": categories or [],
    }


def group_images_by_primary_class(coco: dict) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    images_by_id = {image["id"]: image for image in coco.get("images", [])}
    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in coco.get("annotations", []):
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    groups: dict[int, list[dict]] = {}
    for image_id, image in images_by_id.items():
        annotations = annotations_by_image.get(image_id, [])
        if not annotations:
            continue
        primary_category = int(annotations[0]["category_id"])
        groups.setdefault(primary_category, []).append(image)

    return groups, annotations_by_image


def split_list(items: list[dict], train_ratio: float, val_ratio: float) -> tuple[list[dict], list[dict], list[dict]]:
    total = len(items)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    train_items = items[:train_end]
    val_items = items[train_end:val_end]
    test_items = items[val_end:]
    return train_items, val_items, test_items


def build_split_coco(
    split_name: str,
    split_images: list[dict],
    annotations_by_image: dict[int, list[dict]],
    categories: list[dict],
) -> dict:
    selected_image_ids = {image["id"] for image in split_images}
    split_annotations = []
    next_image_id = 0
    next_annotation_id = 0
    image_id_map = {}
    new_images = []

    for image in split_images:
        new_image = dict(image)
        image_id_map[image["id"]] = next_image_id
        new_image["id"] = next_image_id
        new_images.append(new_image)
        next_image_id += 1

    for old_image_id in selected_image_ids:
        for annotation in annotations_by_image.get(old_image_id, []):
            new_annotation = dict(annotation)
            new_annotation["id"] = next_annotation_id
            new_annotation["image_id"] = image_id_map[old_image_id]
            split_annotations.append(new_annotation)
            next_annotation_id += 1

    return {
        "info": {"description": f"Resplit COCO dataset - {split_name}"},
        "licenses": [],
        "images": new_images,
        "annotations": split_annotations,
        "categories": categories,
    }


def copy_split_images(
    dataset_dir: Path,
    source_splits: list[str],
    split_images: list[dict],
    output_image_dir: Path,
) -> None:
    output_image_dir.mkdir(parents=True, exist_ok=True)
    source_lookup = {}
    for split in source_splits:
        image_dir = resolve_image_dir(dataset_dir, split)
        for image_path in image_dir.iterdir():
            if image_path.is_file():
                if image_path.name == "_annotations.coco.json":
                    continue
                source_lookup[image_path.name] = image_path

    for image in split_images:
        file_name = image["file_name"]
        source_path = source_lookup.get(file_name)
        if source_path is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan untuk file_name={file_name}")
        shutil.copy2(source_path, output_image_dir / file_name)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError("Jumlah train-ratio, val-ratio, dan test-ratio harus 1.0")

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_annotation_dir = output_dir / "annotations"
    output_images_dir = output_dir / "images"
    source_splits = args.source_splits or discover_splits(dataset_dir)

    if not source_splits:
        raise ValueError("Tidak ada split sumber yang ditemukan.")

    random.seed(args.seed)

    merged = merge_coco(dataset_dir, source_splits)
    groups, annotations_by_image = group_images_by_primary_class(merged)
    categories = merged.get("categories", [])

    print(f"Dataset input : {dataset_dir.resolve()}")
    print(f"Source splits : {', '.join(source_splits)}")
    print(f"Output dir    : {output_dir.resolve()}")

    split_buckets = {
        "train": [],
        "val": [],
        "test": [],
    }

    for category_id, images in groups.items():
        shuffled = list(images)
        random.shuffle(shuffled)
        train_items, val_items, test_items = split_list(
            shuffled,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )
        split_buckets["train"].extend(train_items)
        split_buckets["val"].extend(val_items)
        split_buckets["test"].extend(test_items)
        print(
            f"class_id={category_id}: "
            f"train={len(train_items)}, val={len(val_items)}, test={len(test_items)}"
        )

    for split_name, split_images in split_buckets.items():
        split_payload = build_split_coco(
            split_name=split_name,
            split_images=split_images,
            annotations_by_image=annotations_by_image,
            categories=categories,
        )
        save_json(output_annotation_dir / f"{split_name}.json", split_payload)
        copy_split_images(
            dataset_dir=dataset_dir,
            source_splits=source_splits,
            split_images=split_images,
            output_image_dir=output_images_dir / split_name,
        )
        print(
            f"{split_name}: images={len(split_payload['images'])}, "
            f"annotations={len(split_payload['annotations'])}"
        )

    print(f"Hasil resplit disimpan ke: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
