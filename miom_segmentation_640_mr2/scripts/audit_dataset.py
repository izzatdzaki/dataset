from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit dataset YOLO segmentation.")
    parser.add_argument("--grouped-dir", default="data/grouped_coco")
    parser.add_argument("--yolo-root", default="data/yolo_seg")
    parser.add_argument("--report", default="reports/dataset_audit.md")
    return parser.parse_args()


def validate_manifest(grouped_dir: Path) -> tuple[list[dict], dict[str, int]]:
    rows = list(csv.DictReader((grouped_dir / "split_manifest.csv").open()))
    source_splits: dict[str, set[str]] = defaultdict(set)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        source_splits[row["source_key"]].add(row["split"])
        hash_splits[row["sha256"]].add(row["split"])
    source_leaks = sum(len(splits) > 1 for splits in source_splits.values())
    hash_leaks = sum(len(splits) > 1 for splits in hash_splits.values())
    if source_leaks or hash_leaks:
        raise ValueError(
            f"Leakage ditemukan: source={source_leaks}, sha256={hash_leaks}"
        )
    return rows, {
        "unique_sources": len(source_splits),
        "source_leaks": source_leaks,
        "hash_leaks": hash_leaks,
    }


def audit_scenario(scenario_dir: Path) -> dict:
    summary: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        image_dir = scenario_dir / "images" / split
        label_dir = scenario_dir / "labels" / split
        images = sorted(path for path in image_dir.iterdir() if path.is_file())
        labels = sorted(path for path in label_dir.iterdir() if path.is_file())
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        if image_stems != label_stems:
            raise ValueError(
                f"{scenario_dir.name}/{split}: pasangan image-label tidak sama"
            )
        classes: Counter[int] = Counter()
        polygons = 0
        invalid = 0
        for label_path in labels:
            for line in label_path.read_text().splitlines():
                fields = line.split()
                if len(fields) < 7 or (len(fields) - 1) % 2:
                    invalid += 1
                    continue
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
                if class_id not in (0, 1) or any(
                    value < 0.0 or value > 1.0 for value in coords
                ):
                    invalid += 1
                    continue
                classes[class_id] += 1
                polygons += 1
        if invalid:
            raise ValueError(
                f"{scenario_dir.name}/{split}: {invalid} label tidak valid"
            )
        summary[split] = {
            "images": len(images),
            "labels": len(labels),
            "polygons": polygons,
            "miom": classes[0],
            "fetal": classes[1],
        }
    return summary


def main() -> None:
    args = parse_args()
    grouped_dir = Path(args.grouped_dir)
    yolo_root = Path(args.yolo_root)
    report_path = Path(args.report)
    rows, leakage = validate_manifest(grouped_dir)
    scenarios = sorted(path for path in yolo_root.iterdir() if path.is_dir())
    scenario_results = {path.name: audit_scenario(path) for path in scenarios}

    manifest_counts = Counter(row["split"] for row in rows)
    source_counts = {
        split: len({row["source_key"] for row in rows if row["split"] == split})
        for split in ("train", "val", "test")
    }
    lines = [
        "# Audit Dataset Miom–Fetal 640 / Mask Ratio 2",
        "",
        "## Pemeriksaan sumber",
        "",
        f"- Total citra: {len(rows)}",
        f"- Total sumber unik: {leakage['unique_sources']}",
        f"- Leakage source key: {leakage['source_leaks']}",
        f"- Leakage SHA-256: {leakage['hash_leaks']}",
        "- Kelas akhir: `0 = miom`, `1 = fetal`",
        "",
        "## Split berbasis sumber",
        "",
        "| Split | Citra | Sumber unik |",
        "|---|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        lines.append(
            f"| {split} | {manifest_counts[split]} | {source_counts[split]} |"
        )
    for scenario, result in scenario_results.items():
        metadata_path = (
            yolo_root.parent / "preprocessed" / scenario / "preprocessing.json"
        )
        metadata = (
            json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        )
        lines.extend(
            [
                "",
                f"## Skenario `{scenario}`",
                "",
                f"- Konfigurasi: `{json.dumps(metadata, ensure_ascii=False)}`",
                "",
                "| Split | Images | Labels | Polygons | Miom | Fetal |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for split in ("train", "val", "test"):
            item = result[split]
            lines.append(
                f"| {split} | {item['images']} | {item['labels']} | "
                f"{item['polygons']} | {item['miom']} | {item['fetal']} |"
            )
    lines.extend(
        [
            "",
            "## Status",
            "",
            "Dataset lulus pemeriksaan pasangan image-label, kelas, koordinat polygon, "
            "source leakage, dan duplicate-file leakage.",
            "",
            "Validation dan test tidak menerima augmentasi acak. Augmentasi training "
            "dijalankan secara online oleh Ultralytics.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")
    print(f"Audit lulus: {report_path.resolve()}")


if __name__ == "__main__":
    main()
