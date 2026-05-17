from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalisasi kategori COCO dengan menggabungkan nama kelas duplikat."
    )
    parser.add_argument(
        "--dataset-dir",
        default="fix.v4i.coco",
        help="Root dataset input.",
    )
    parser.add_argument(
        "--output-dir",
        default="normalized_dataset",
        help="Folder output dataset hasil normalisasi.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Daftar split. Default: auto-detect dari folder yang punya _annotations.coco.json",
    )
    return parser.parse_args()


def discover_splits(dataset_dir: Path) -> list[str]:
    splits = []
    for child in sorted(dataset_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "_annotations.coco.json").exists():
            splits.append(child.name)
    return splits


def load_coco(path: Path) -> dict:
    return json.loads(path.read_text())


def normalize_name(name: str) -> str:
    return name.strip().lower()


def build_category_mapping(coco_payloads: list[dict]) -> tuple[dict[tuple[str, int], int], list[dict]]:
    name_to_new_id: dict[str, int] = {}
    old_to_new: dict[tuple[str, int], int] = {}
    categories_out: list[dict] = []

    for payload in coco_payloads:
        for category in payload.get("categories", []):
            old_id = int(category["id"])
            old_name = str(category.get("name", f"class_{old_id}"))
            normalized = normalize_name(old_name)

            if normalized not in name_to_new_id:
                new_id = len(name_to_new_id)
                name_to_new_id[normalized] = new_id
                categories_out.append(
                    {
                        "id": new_id,
                        "name": normalized,
                        "supercategory": category.get("supercategory", "none"),
                    }
                )

            old_to_new[(old_name, old_id)] = name_to_new_id[normalized]

    return old_to_new, categories_out


def rewrite_annotations(payload: dict, old_to_new: dict[tuple[str, int], int]) -> dict:
    categories_by_id = {
        int(category["id"]): str(category.get("name", f"class_{category['id']}"))
        for category in payload.get("categories", [])
    }

    rewritten = []
    for annotation in payload.get("annotations", []):
        new_annotation = dict(annotation)
        old_id = int(annotation["category_id"])
        old_name = categories_by_id[old_id]
        new_annotation["category_id"] = old_to_new[(old_name, old_id)]
        rewritten.append(new_annotation)

    result = dict(payload)
    result["annotations"] = rewritten
    return result


def copy_split_images(source_split_dir: Path, output_split_dir: Path) -> int:
    output_split_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source_split_dir.iterdir()):
        if not path.is_file():
            continue
        if path.name == "_annotations.coco.json":
            continue
        shutil.copy2(path, output_split_dir / path.name)
        count += 1
    return count


def save_coco(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    splits = args.splits or discover_splits(dataset_dir)

    if not splits:
        raise SystemExit("Tidak ada split yang ditemukan.")

    coco_payloads = []
    for split in splits:
        annotation_path = dataset_dir / split / "_annotations.coco.json"
        if not annotation_path.exists():
            raise SystemExit(f"File anotasi tidak ditemukan: {annotation_path}")
        coco_payloads.append(load_coco(annotation_path))

    old_to_new, categories_out = build_category_mapping(coco_payloads)

    print(f"Dataset input  : {dataset_dir.resolve()}")
    print(f"Output dataset : {output_dir.resolve()}")
    print(f"Splits         : {', '.join(splits)}")
    print("Mapping kategori:")
    for (old_name, old_id), new_id in sorted(old_to_new.items(), key=lambda item: (item[1], item[0][1])):
        print(f"- old_id={old_id}, old_name={old_name} -> new_id={new_id}")

    for split, payload in zip(splits, coco_payloads):
        split_dir = dataset_dir / split
        output_split_dir = output_dir / split

        rewritten = rewrite_annotations(payload, old_to_new)
        rewritten["categories"] = categories_out

        copied_images = copy_split_images(split_dir, output_split_dir)
        save_coco(output_split_dir / "_annotations.coco.json", rewritten)

        print(
            f"{split}: "
            f"images={copied_images}, "
            f"annotations={len(rewritten.get('annotations', []))}, "
            f"categories={len(categories_out)}"
        )

    print("Selesai.")


if __name__ == "__main__":
    main()
