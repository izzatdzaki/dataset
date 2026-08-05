from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import to_rgba
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = PROJECT_ROOT / "outputs" / "reports"


COLORS = {
    "miom": "#ffd400",
    "fetal": "#00d5e5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Membuat preview mask COCO dengan kontur tipis."
    )
    parser.add_argument("--dataset-dir", default="data/coco_grouped")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--target-class", choices=["miom", "fetal"], default="miom")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--border-width", type=float, default=1.2)
    parser.add_argument("--fill-alpha", type=float, default=0.12)
    parser.add_argument(
        "--output",
        default=None,
        help="Default: outputs/reports/ground_truth_<kelas>_masks.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    payload = json.loads(
        (dataset_dir / "annotations" / f"{args.split}.json").read_text()
    )
    images_by_id = {int(image["id"]): image for image in payload["images"]}
    category_names = {
        int(category["id"]): str(category["name"])
        for category in payload["categories"]
    }
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in payload["annotations"]:
        class_name = category_names[int(annotation["category_id"])]
        if class_name == args.target_class:
            annotations_by_image[int(annotation["image_id"])].append(annotation)

    selected_ids = list(annotations_by_image)[: max(1, args.limit)]
    columns = max(1, min(args.columns, len(selected_ids)))
    rows = math.ceil(len(selected_ids) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))
    axes_list = list(getattr(axes, "flat", [axes]))
    color = COLORS[args.target_class]

    for axis, image_id in zip(axes_list, selected_ids):
        image_info = images_by_id[image_id]
        image_path = dataset_dir / "images" / args.split / image_info["file_name"]
        axis.imshow(Image.open(image_path).convert("RGB"))
        axis.set_title(image_info["file_name"], fontsize=8)
        axis.axis("off")

        for annotation in annotations_by_image[image_id]:
            for segment in annotation.get("segmentation", []):
                points = [
                    (float(segment[index]), float(segment[index + 1]))
                    for index in range(0, len(segment), 2)
                ]
                axis.add_patch(
                    patches.Polygon(
                        points,
                        closed=True,
                        linewidth=args.border_width,
                        edgecolor=color,
                        facecolor=to_rgba(color, args.fill_alpha),
                        joinstyle="round",
                    )
                )

    for axis in axes_list[len(selected_ids) :]:
        axis.axis("off")

    output_path = (
        Path(args.output)
        if args.output
        else DEFAULT_REPORTS / f"ground_truth_{args.target_class}_masks.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Preview disimpan: {output_path.resolve()}")


if __name__ == "__main__":
    main()
