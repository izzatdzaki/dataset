from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Buat perbandingan preprocessing.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--output", default="reports/augmentation_preview/preprocessing_comparison.jpg"
    )
    parser.add_argument("--count", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from PIL import Image, ImageDraw, ImageFont

    data_dir = Path(args.data_dir)
    scenarios = ("source", "baseline", "clahe", "clahe_lee")
    rows = list(
        csv.DictReader((data_dir / "grouped_coco" / "split_manifest.csv").open())
    )
    selected: list[str] = []
    target_per_class = max(args.count // 2, 1)
    for class_name in ("miom", "fetal"):
        seen_sources: set[str] = set()
        candidates = sorted(
            (
                row
                for row in rows
                if row["split"] == "train" and row["class_name"] == class_name
            ),
            key=lambda row: (row["source_key"], row["file_name"]),
        )
        for row in candidates:
            if row["source_key"] in seen_sources:
                continue
            selected.append(row["file_name"])
            seen_sources.add(row["source_key"])
            if len(seen_sources) == target_per_class:
                break
    selected = selected[: args.count]
    if not selected:
        raise ValueError("Tidak ada gambar untuk preview.")

    thumb_size = 256
    header = 34
    canvas = Image.new(
        "RGB",
        (thumb_size * len(scenarios), (thumb_size + header) * len(selected)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    grouped_train = data_dir / "grouped_coco" / "images" / "train"
    for row, file_name in enumerate(selected):
        for column, scenario in enumerate(scenarios):
            if scenario == "source":
                path = grouped_train / file_name
            else:
                path = (
                    data_dir
                    / "preprocessed"
                    / scenario
                    / "images"
                    / "train"
                    / file_name
                )
            image = Image.open(path).convert("RGB")
            image.thumbnail((thumb_size, thumb_size))
            x = column * thumb_size + (thumb_size - image.width) // 2
            y = row * (thumb_size + header) + header
            canvas.paste(image, (x, y))
            draw.text(
                (column * thumb_size + 6, row * (thumb_size + header) + 8),
                scenario,
                fill="black",
                font=font,
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    print(f"Preview: {output.resolve()}")


if __name__ == "__main__":
    main()
