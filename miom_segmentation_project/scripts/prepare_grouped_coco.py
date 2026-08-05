from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ImageRecord:
    source_split: str
    source_dir: Path
    source_key: str
    image: dict
    annotations: list[dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Membagi COCO berdasarkan citra sumber, bukan varian augmentasi, "
            "agar tidak terjadi leakage antar-split."
        )
    )
    parser.add_argument("--dataset-dir", default="../normalized_dataset")
    parser.add_argument("--output-dir", default="data/coco_grouped")
    parser.add_argument("--source-splits", nargs="+", default=None)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def source_key(file_name: str) -> str:
    """Remove the Roboflow augmentation suffix while preserving the source ID."""
    return file_name.split(".rf.", maxsplit=1)[0]


def discover_splits(dataset_dir: Path) -> list[str]:
    return [
        child.name
        for child in sorted(dataset_dir.iterdir())
        if child.is_dir() and (child / "_annotations.coco.json").exists()
    ]


def load_records(dataset_dir: Path, splits: list[str]) -> tuple[list[ImageRecord], list[dict]]:
    records: list[ImageRecord] = []
    canonical_categories: list[dict] | None = None

    for split in splits:
        split_dir = dataset_dir / split
        payload = json.loads((split_dir / "_annotations.coco.json").read_text())
        categories = payload.get("categories", [])
        if canonical_categories is None:
            canonical_categories = categories
        elif [(c["id"], c["name"]) for c in categories] != [
            (c["id"], c["name"]) for c in canonical_categories
        ]:
            raise ValueError(f"Kategori tidak konsisten pada split {split}")

        annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in payload.get("annotations", []):
            annotations_by_image[int(annotation["image_id"])].append(annotation)

        for image in payload.get("images", []):
            image_id = int(image["id"])
            annotations = annotations_by_image.get(image_id, [])
            if not annotations:
                raise ValueError(f"Gambar tanpa anotasi: {image['file_name']}")
            records.append(
                ImageRecord(
                    source_split=split,
                    source_dir=split_dir,
                    source_key=source_key(str(image["file_name"])),
                    image=image,
                    annotations=annotations,
                )
            )

    return records, canonical_categories or []


def validate_segmentations(records: list[ImageRecord]) -> None:
    for record in records:
        width = float(record.image["width"])
        height = float(record.image["height"])
        for annotation in record.annotations:
            segmentation = annotation.get("segmentation")
            if not isinstance(segmentation, list) or not segmentation:
                raise ValueError(
                    f"Segmentasi poligon tidak tersedia: {record.image['file_name']}"
                )
            for polygon in segmentation:
                if len(polygon) < 6 or len(polygon) % 2:
                    raise ValueError(
                        f"Poligon tidak valid: {record.image['file_name']}"
                    )
                for x, y in zip(polygon[::2], polygon[1::2]):
                    if not (0 <= float(x) <= width and 0 <= float(y) <= height):
                        raise ValueError(
                            f"Titik poligon keluar gambar: {record.image['file_name']}"
                        )


def group_records(
    records: list[ImageRecord],
) -> dict[str, list[ImageRecord]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.source_key].append(record)
    return dict(groups)


def category_for_group(group: list[ImageRecord]) -> int:
    categories = {
        int(annotation["category_id"])
        for record in group
        for annotation in record.annotations
    }
    if len(categories) != 1:
        raise ValueError(
            f"Satu sumber memiliki beberapa kelas: {group[0].source_key} -> {categories}"
        )
    return next(iter(categories))


def allocation_score(counts: dict[str, int], targets: dict[str, float]) -> float:
    return sum(
        ((counts[split] - targets[split]) / max(targets[split], 1.0)) ** 2
        for split in ("train", "val", "test")
    )


def allocate_class_groups(
    groups: list[tuple[str, list[ImageRecord]]],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, list[tuple[str, list[ImageRecord]]]]:
    """Greedy multi-start allocation minimizing image-count ratio error."""
    total_images = sum(len(group) for _, group in groups)
    targets = {split: total_images * ratio for split, ratio in ratios.items()}
    best: dict[str, list[tuple[str, list[ImageRecord]]]] | None = None
    best_score = float("inf")

    for _ in range(1000):
        shuffled = list(groups)
        rng.shuffle(shuffled)
        shuffled.sort(key=lambda item: len(item[1]), reverse=True)
        buckets = {split: [] for split in ratios}
        counts = {split: 0 for split in ratios}

        for item in shuffled:
            size = len(item[1])
            candidate_splits = list(ratios)
            rng.shuffle(candidate_splits)
            selected = min(
                candidate_splits,
                key=lambda split: allocation_score(
                    {**counts, split: counts[split] + size}, targets
                ),
            )
            buckets[selected].append(item)
            counts[selected] += size

        if all(buckets.values()):
            score = allocation_score(counts, targets)
            if score < best_score:
                best = buckets
                best_score = score

    if best is None:
        raise ValueError("Gagal membuat split; jumlah kelompok mungkin terlalu sedikit.")
    return best


def split_groups(
    groups: dict[str, list[ImageRecord]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[ImageRecord]]:
    by_category: dict[int, list[tuple[str, list[ImageRecord]]]] = defaultdict(list)
    for key, group in groups.items():
        by_category[category_for_group(group)].append((key, group))

    output = {split: [] for split in ratios}
    rng = random.Random(seed)
    for category_id in sorted(by_category):
        allocated = allocate_class_groups(by_category[category_id], ratios, rng)
        for split, entries in allocated.items():
            for _, group in entries:
                output[split].extend(group)

    for split in output:
        rng.shuffle(output[split])
    return output


def build_coco(records: list[ImageRecord], categories: list[dict], split: str) -> dict:
    images: list[dict] = []
    annotations: list[dict] = []
    next_annotation_id = 0

    for new_image_id, record in enumerate(records):
        image = dict(record.image)
        old_image_id = int(image["id"])
        image["id"] = new_image_id
        images.append(image)
        for source_annotation in record.annotations:
            annotation = dict(source_annotation)
            if int(annotation["image_id"]) != old_image_id:
                raise ValueError("Relasi image_id pada COCO tidak konsisten.")
            annotation["id"] = next_annotation_id
            annotation["image_id"] = new_image_id
            annotations.append(annotation)
            next_annotation_id += 1

    return {
        "info": {
            "description": f"Leakage-safe source-grouped COCO segmentation - {split}"
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def write_outputs(
    split_records: dict[str, list[ImageRecord]],
    categories: list[dict],
    output_dir: Path,
) -> None:
    report_rows: list[dict] = []
    category_names = {int(c["id"]): str(c["name"]) for c in categories}

    for split, records in split_records.items():
        image_dir = output_dir / "images" / split
        annotation_dir = output_dir / "annotations"
        image_dir.mkdir(parents=True, exist_ok=True)
        annotation_dir.mkdir(parents=True, exist_ok=True)

        payload = build_coco(records, categories, split)
        (annotation_dir / f"{split}.json").write_text(json.dumps(payload, indent=2))

        for record in records:
            file_name = str(record.image["file_name"])
            source_path = record.source_dir / file_name
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            shutil.copy2(source_path, image_dir / file_name)
            class_ids = sorted(
                {
                    int(annotation["category_id"])
                    for annotation in record.annotations
                }
            )
            report_rows.append(
                {
                    "split": split,
                    "source_key": record.source_key,
                    "file_name": file_name,
                    "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    "classes": "|".join(category_names[c] for c in class_ids),
                }
            )

    report_path = output_dir / "split_manifest.csv"
    with report_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=report_rows[0].keys())
        writer.writeheader()
        writer.writerows(report_rows)


def validate_no_leakage(output_dir: Path) -> None:
    rows = list(csv.DictReader((output_dir / "split_manifest.csv").open()))
    for field in ("source_key", "sha256"):
        splits_by_value: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            splits_by_value[row[field]].add(row["split"])
        leaked = {
            value: splits
            for value, splits in splits_by_value.items()
            if len(splits) > 1
        }
        if leaked:
            raise ValueError(f"Leakage berdasarkan {field}: {len(leaked)} kelompok")


def main() -> None:
    args = parse_args()
    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError("Jumlah rasio train, val, dan test harus 1.0.")

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    splits = args.source_splits or discover_splits(dataset_dir)
    records, categories = load_records(dataset_dir, splits)
    validate_segmentations(records)
    groups = group_records(records)
    split_records = split_groups(
        groups,
        {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        args.seed,
    )
    write_outputs(split_records, categories, output_dir)
    validate_no_leakage(output_dir)

    category_names = {int(c["id"]): str(c["name"]) for c in categories}
    print(f"Input              : {dataset_dir.resolve()}")
    print(f"Output             : {output_dir.resolve()}")
    print(f"Kelompok sumber    : {len(groups)}")
    for split, split_items in split_records.items():
        class_counts = Counter(
            category_names[int(annotation["category_id"])]
            for record in split_items
            for annotation in record.annotations
        )
        source_count = len({record.source_key for record in split_items})
        print(
            f"{split:5}: images={len(split_items)}, sources={source_count}, "
            f"classes={dict(class_counts)}"
        )
    print("Validasi leakage   : LULUS (source_key dan SHA-256)")


if __name__ == "__main__":
    main()
