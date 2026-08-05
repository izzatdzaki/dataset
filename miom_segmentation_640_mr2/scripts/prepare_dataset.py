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


CLASS_NAMES = ("miom", "fetal")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass
class Record:
    source_split: str
    source_dir: Path
    source_key: str
    image: dict
    annotations: list[dict]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalisasi kelas COCO dan split leakage-safe berdasarkan sumber."
    )
    parser.add_argument("--source-dir", default="data/source_coco")
    parser.add_argument("--normalized-dir", default="data/normalized_coco")
    parser.add_argument("--grouped-dir", default="data/grouped_coco")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def source_key(file_name: str) -> str:
    return file_name.split(".rf.", maxsplit=1)[0]


def validate_polygon(annotation: dict, image: dict) -> None:
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        raise ValueError(f"Segmentasi kosong: {image['file_name']}")
    width = float(image["width"])
    height = float(image["height"])
    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError(f"Poligon tidak valid: {image['file_name']}")
        for x, y in zip(polygon[::2], polygon[1::2]):
            if not (0 <= float(x) <= width and 0 <= float(y) <= height):
                raise ValueError(f"Titik poligon keluar gambar: {image['file_name']}")


def normalize_source(source_dir: Path, output_dir: Path) -> list[Record]:
    records: list[Record] = []
    canonical_categories = [
        {"id": index, "name": name, "supercategory": "ultrasound"}
        for index, name in enumerate(CLASS_NAMES)
    ]

    for split_dir in sorted(source_dir.iterdir()):
        annotation_path = split_dir / "_annotations.coco.json"
        if not split_dir.is_dir() or not annotation_path.exists():
            continue

        payload = json.loads(annotation_path.read_text())
        old_categories = {
            int(category["id"]): str(category["name"]).strip().lower()
            for category in payload.get("categories", [])
        }
        category_mapping: dict[int, int] = {}
        for old_id, name in old_categories.items():
            if name not in CLASS_NAMES:
                raise ValueError(f"Kategori tidak dikenal: id={old_id}, name={name}")
            category_mapping[old_id] = CLASS_NAMES.index(name)

        annotations_by_image: dict[int, list[dict]] = defaultdict(list)
        normalized_annotations: list[dict] = []
        for new_id, source_annotation in enumerate(payload.get("annotations", [])):
            annotation = dict(source_annotation)
            annotation["id"] = new_id
            annotation["category_id"] = category_mapping[int(annotation["category_id"])]
            annotations_by_image[int(annotation["image_id"])].append(annotation)
            normalized_annotations.append(annotation)

        output_split = output_dir / split_dir.name
        output_split.mkdir(parents=True, exist_ok=True)
        normalized_payload = dict(payload)
        normalized_payload["categories"] = canonical_categories
        normalized_payload["annotations"] = normalized_annotations
        (output_split / "_annotations.coco.json").write_text(
            json.dumps(normalized_payload, indent=2)
        )

        for image in payload.get("images", []):
            file_name = str(image["file_name"])
            source_path = split_dir / file_name
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            shutil.copy2(source_path, output_split / file_name)
            annotations = annotations_by_image.get(int(image["id"]), [])
            if not annotations:
                raise ValueError(f"Gambar tanpa anotasi: {file_name}")
            for annotation in annotations:
                validate_polygon(annotation, image)
            records.append(
                Record(
                    source_split=split_dir.name,
                    source_dir=split_dir,
                    source_key=source_key(file_name),
                    image=dict(image),
                    annotations=annotations,
                )
            )
    if not records:
        raise ValueError(f"Tidak ada split COCO ditemukan di {source_dir}")
    return records


def group_records(records: list[Record]) -> dict[str, list[Record]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.source_key].append(record)
    return dict(groups)


def class_for_group(group: list[Record]) -> int:
    class_ids = {
        int(annotation["category_id"])
        for record in group
        for annotation in record.annotations
    }
    if len(class_ids) != 1:
        raise ValueError(
            f"Sumber {group[0].source_key} memiliki beberapa kelas: {class_ids}"
        )
    return next(iter(class_ids))


def allocation_score(counts: dict[str, int], targets: dict[str, float]) -> float:
    return sum(
        ((counts[split] - targets[split]) / max(targets[split], 1.0)) ** 2
        for split in RATIOS
    )


def allocate_class_groups(
    groups: list[tuple[str, list[Record]]], rng: random.Random
) -> dict[str, list[tuple[str, list[Record]]]]:
    total_images = sum(len(group) for _, group in groups)
    targets = {split: total_images * ratio for split, ratio in RATIOS.items()}
    best = None
    best_score = float("inf")

    for _ in range(2000):
        shuffled = list(groups)
        rng.shuffle(shuffled)
        shuffled.sort(key=lambda item: len(item[1]), reverse=True)
        buckets = {split: [] for split in RATIOS}
        counts = {split: 0 for split in RATIOS}
        for item in shuffled:
            size = len(item[1])
            candidates = list(RATIOS)
            rng.shuffle(candidates)
            selected = min(
                candidates,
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
        raise ValueError("Gagal membuat split yang tidak kosong.")
    return best


def split_groups(
    groups: dict[str, list[Record]], seed: int
) -> dict[str, list[Record]]:
    by_class: dict[int, list[tuple[str, list[Record]]]] = defaultdict(list)
    for key, group in groups.items():
        by_class[class_for_group(group)].append((key, group))

    result = {split: [] for split in RATIOS}
    rng = random.Random(seed)
    for class_id in sorted(by_class):
        allocated = allocate_class_groups(by_class[class_id], rng)
        for split, entries in allocated.items():
            for _, group in entries:
                result[split].extend(group)
    for records in result.values():
        rng.shuffle(records)
    return result


def build_coco(records: list[Record], split: str) -> dict:
    images: list[dict] = []
    annotations: list[dict] = []
    for new_image_id, record in enumerate(records):
        old_image_id = int(record.image["id"])
        image = dict(record.image)
        image["id"] = new_image_id
        images.append(image)
        for source_annotation in record.annotations:
            if int(source_annotation["image_id"]) != old_image_id:
                raise ValueError("Relasi image_id COCO tidak konsisten.")
            annotation = dict(source_annotation)
            annotation["id"] = len(annotations)
            annotation["image_id"] = new_image_id
            annotations.append(annotation)
    return {
        "info": {
            "description": f"Miom-fetal leakage-safe COCO segmentation ({split})"
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index, "name": name, "supercategory": "ultrasound"}
            for index, name in enumerate(CLASS_NAMES)
        ],
    }


def write_grouped(split_records: dict[str, list[Record]], output_dir: Path) -> None:
    annotation_dir = output_dir / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for split, records in split_records.items():
        image_dir = output_dir / "images" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        (annotation_dir / f"{split}.json").write_text(
            json.dumps(build_coco(records, split), indent=2)
        )
        for record in records:
            file_name = str(record.image["file_name"])
            source_path = record.source_dir / file_name
            shutil.copy2(source_path, image_dir / file_name)
            class_id = class_for_group([record])
            manifest.append(
                {
                    "split": split,
                    "source_key": record.source_key,
                    "file_name": file_name,
                    "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                }
            )

    with (output_dir / "split_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)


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
            raise ValueError(f"Leakage berdasarkan {field}: {len(leaked)}")


def print_summary(split_records: dict[str, list[Record]]) -> None:
    print("Split hasil:")
    for split, records in split_records.items():
        source_count = len({record.source_key for record in records})
        class_counts = Counter(
            CLASS_NAMES[class_for_group([record])] for record in records
        )
        print(
            f"  {split}: images={len(records)}, sources={source_count}, "
            f"miom={class_counts['miom']}, fetal={class_counts['fetal']}"
        )


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir)
    normalized_dir = Path(args.normalized_dir)
    grouped_dir = Path(args.grouped_dir)
    for target in (normalized_dir, grouped_dir):
        if target.exists():
            raise FileExistsError(
                f"Output sudah ada dan tidak akan ditimpa: {target}"
            )
    records = normalize_source(source_dir, normalized_dir)
    groups = group_records(records)
    split_records = split_groups(groups, args.seed)
    write_grouped(split_records, grouped_dir)
    validate_no_leakage(grouped_dir)
    print(f"Total: images={len(records)}, unique_sources={len(groups)}")
    print_summary(split_records)
    print(f"Output normalized: {normalized_dir.resolve()}")
    print(f"Output grouped: {grouped_dir.resolve()}")


if __name__ == "__main__":
    main()
