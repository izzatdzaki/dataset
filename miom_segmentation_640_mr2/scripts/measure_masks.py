from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_CSV = (
    PROJECT_ROOT / "outputs" / "reports" / "miom_measurements.csv"
)


CSV_FIELDS = [
    "measurement_source",
    "image_name",
    "image_path",
    "source_key",
    "instance_id",
    "annotation_id",
    "class_name",
    "confidence",
    "area_px2",
    "perimeter_px",
    "major_axis_px",
    "minor_axis_px",
    "equivalent_diameter_px",
    "pixel_spacing_row_mm",
    "pixel_spacing_col_mm",
    "area_mm2",
    "perimeter_mm",
    "major_axis_mm",
    "minor_axis_mm",
    "equivalent_diameter_mm",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mengukur luas dan dimensi miom dari kontur COCO ground truth "
            "atau mask prediksi YOLOv8-Seg."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--coco-annotation-json")
    mode.add_argument("--model", help="Model YOLOv8-Seg best.pt.")
    parser.add_argument("--image-dir", help="Wajib untuk mode COCO.")
    parser.add_argument("--source", help="Wajib untuk mode prediksi.")
    parser.add_argument("--target-class", default="miom")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--pixel-spacing-mm",
        nargs="+",
        type=float,
        default=None,
        metavar="MM",
        help="Satu nilai isotropik atau dua nilai [row_mm col_mm].",
    )
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--save-preview-dir", default=None)
    parser.add_argument("--border-width", type=int, default=2)
    parser.add_argument("--fill-alpha", type=int, default=35)
    parser.add_argument(
        "--unique-source-only",
        action="store_true",
        help=(
            "Ukur satu varian per citra sumber Roboflow agar objek/pasien "
            "tidak terhitung berulang."
        ),
    )
    return parser.parse_args()


def parse_spacing(values: list[float] | None) -> tuple[float, float] | None:
    if not values:
        return None
    if len(values) == 1:
        spacing = (values[0], values[0])
    elif len(values) == 2:
        spacing = (values[0], values[1])
    else:
        raise SystemExit("--pixel-spacing-mm menerima satu atau dua angka.")
    if min(spacing) <= 0:
        raise SystemExit("Pixel spacing harus lebih besar dari nol.")
    return spacing


def as_contour(points) -> np.ndarray:
    contour = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(contour) < 3:
        raise ValueError("Kontur minimal memiliki tiga titik.")
    return contour


def source_key(file_name: str) -> str:
    return file_name.split(".rf.", maxsplit=1)[0]


def contour_geometry(
    contours: list[np.ndarray],
    spacing: tuple[float, float] | None = None,
) -> dict[str, float]:
    if spacing:
        row_mm, col_mm = spacing
        scale = np.asarray([col_mm, row_mm], dtype=np.float32)
        measured_contours = [contour * scale for contour in contours]
    else:
        measured_contours = contours

    area = sum(
        abs(float(cv2.contourArea(contour)))
        for contour in measured_contours
    )
    perimeter = sum(
        float(cv2.arcLength(contour.reshape(-1, 1, 2), True))
        for contour in measured_contours
    )
    all_points = np.concatenate(measured_contours).astype(np.float32)
    (_, _), (side_a, side_b), _ = cv2.minAreaRect(all_points)
    return {
        "area": area,
        "perimeter": perimeter,
        "major_axis": max(float(side_a), float(side_b)),
        "minor_axis": min(float(side_a), float(side_b)),
        "equivalent_diameter": (
            math.sqrt(4.0 * area / math.pi) if area > 0 else 0.0
        ),
    }


def measurement_row(
    source: str,
    image_path: Path,
    instance_id: int,
    annotation_id: int | None,
    class_name: str,
    confidence: float | None,
    contours: list[np.ndarray],
    spacing: tuple[float, float] | None,
) -> dict:
    px = contour_geometry(contours)
    mm = contour_geometry(contours, spacing) if spacing else None
    return {
        "measurement_source": source,
        "image_name": image_path.name,
        "image_path": str(image_path.resolve()),
        "source_key": source_key(image_path.name),
        "instance_id": instance_id,
        "annotation_id": annotation_id,
        "class_name": class_name,
        "confidence": round(confidence, 6) if confidence is not None else None,
        "area_px2": round(px["area"], 3),
        "perimeter_px": round(px["perimeter"], 3),
        "major_axis_px": round(px["major_axis"], 3),
        "minor_axis_px": round(px["minor_axis"], 3),
        "equivalent_diameter_px": round(px["equivalent_diameter"], 3),
        "pixel_spacing_row_mm": spacing[0] if spacing else None,
        "pixel_spacing_col_mm": spacing[1] if spacing else None,
        "area_mm2": round(mm["area"], 3) if mm else None,
        "perimeter_mm": round(mm["perimeter"], 3) if mm else None,
        "major_axis_mm": round(mm["major_axis"], 3) if mm else None,
        "minor_axis_mm": round(mm["minor_axis"], 3) if mm else None,
        "equivalent_diameter_mm": (
            round(mm["equivalent_diameter"], 3) if mm else None
        ),
    }


def load_ground_truth(
    annotation_path: Path,
    image_dir: Path,
    target_class: str,
    spacing: tuple[float, float] | None,
    unique_source_only: bool,
) -> tuple[list[dict], dict[Path, list[tuple[dict, list[np.ndarray]]]]]:
    payload = json.loads(annotation_path.read_text())
    categories = {
        int(category["id"]): str(category["name"])
        for category in payload.get("categories", [])
    }
    images = {
        int(image["id"]): image
        for image in payload.get("images", [])
    }
    rows: list[dict] = []
    previews: dict[Path, list[tuple[dict, list[np.ndarray]]]] = defaultdict(list)
    instance_by_image: dict[int, int] = defaultdict(int)
    measured_sources: set[str] = set()

    for annotation in payload.get("annotations", []):
        class_name = categories[int(annotation["category_id"])]
        if class_name.lower() != target_class.lower():
            continue
        image_id = int(annotation["image_id"])
        image_path = image_dir / str(images[image_id]["file_name"])
        key = source_key(image_path.name)
        if unique_source_only and key in measured_sources:
            continue
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        contours = [
            as_contour(
                [
                    (float(segment[index]), float(segment[index + 1]))
                    for index in range(0, len(segment), 2)
                ]
            )
            for segment in annotation.get("segmentation", [])
            if len(segment) >= 6
        ]
        if not contours:
            continue
        instance_by_image[image_id] += 1
        row = measurement_row(
            "coco_segmentation_ground_truth",
            image_path,
            instance_by_image[image_id],
            int(annotation["id"]),
            class_name,
            None,
            contours,
            spacing,
        )
        rows.append(row)
        previews[image_path].append((row, contours))
        measured_sources.add(key)
    return rows, previews


def load_predictions(
    model_path: Path,
    source: str,
    target_class: str,
    confidence_threshold: float,
    imgsz: int,
    device: str,
    spacing: tuple[float, float] | None,
    unique_source_only: bool,
) -> tuple[list[dict], dict[Path, list[tuple[dict, list[np.ndarray]]]]]:
    from ultralytics import YOLO

    results = YOLO(str(model_path)).predict(
        source=source,
        conf=confidence_threshold,
        imgsz=imgsz,
        device=device,
        retina_masks=True,
        verbose=False,
    )
    rows: list[dict] = []
    previews: dict[Path, list[tuple[dict, list[np.ndarray]]]] = defaultdict(list)
    measured_sources: set[str] = set()
    for result in results:
        image_path = Path(result.path)
        key = source_key(image_path.name)
        if unique_source_only and key in measured_sources:
            continue
        if result.boxes is None or result.masks is None:
            continue
        class_ids = result.boxes.cls.detach().cpu().tolist()
        confidences = result.boxes.conf.detach().cpu().tolist()
        instance_id = 0
        for class_id, confidence, polygon in zip(
            class_ids, confidences, result.masks.xy
        ):
            class_name = str(result.names[int(class_id)])
            if class_name.lower() != target_class.lower():
                continue
            contours = [as_contour(polygon)]
            instance_id += 1
            row = measurement_row(
                "yolov8_seg_prediction",
                image_path,
                instance_id,
                None,
                class_name,
                float(confidence),
                contours,
                spacing,
            )
            rows.append(row)
            previews[image_path].append((row, contours))
            measured_sources.add(key)
    return rows, previews


def axis_segments(
    contours: list[np.ndarray],
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    center, (side_a, side_b), angle = cv2.minAreaRect(
        np.concatenate(contours).astype(np.float32)
    )
    angle_rad = math.radians(angle)
    vector_a = np.asarray([math.cos(angle_rad), math.sin(angle_rad)])
    vector_b = np.asarray([-math.sin(angle_rad), math.cos(angle_rad)])
    if side_a >= side_b:
        axes = ((vector_a, side_a), (vector_b, side_b))
    else:
        axes = ((vector_b, side_b), (vector_a, side_a))
    center_array = np.asarray(center)
    segments = []
    for vector, length in axes:
        start = tuple(np.rint(center_array - vector * length / 2).astype(int))
        end = tuple(np.rint(center_array + vector * length / 2).astype(int))
        segments.append((start, end))
    return segments


def preview_label(row: dict) -> str:
    if row["area_mm2"] is not None:
        return (
            f"{row['class_name']} A={row['area_mm2']:.1f}mm2 "
            f"L={row['major_axis_mm']:.1f}mm W={row['minor_axis_mm']:.1f}mm"
        )
    return (
        f"{row['class_name']} A={row['area_px2']:.0f}px2 "
        f"L={row['major_axis_px']:.1f}px W={row['minor_axis_px']:.1f}px"
    )


def save_previews(
    previews: dict[Path, list[tuple[dict, list[np.ndarray]]]],
    output_dir: Path,
    border_width: int,
    fill_alpha: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    for image_path, instances in previews.items():
        image = Image.open(image_path).convert("RGBA")
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for row, contours in instances:
            for contour in contours:
                points = [tuple(map(float, point)) for point in contour]
                draw.polygon(points, fill=(255, 212, 0, fill_alpha))
                draw.line(
                    points + [points[0]],
                    fill=(255, 212, 0, 255),
                    width=max(1, border_width),
                    joint="curve",
                )
            major, minor = axis_segments(contours)
            draw.line(major, fill=(0, 255, 90, 255), width=1)
            draw.line(minor, fill=(0, 220, 255, 255), width=1)
            all_points = np.concatenate(contours)
            x = int(max(0, np.min(all_points[:, 0])))
            y = int(max(0, np.min(all_points[:, 1]) - 14))
            label = preview_label(row)
            text_box = draw.textbbox((x, y), label, font=font)
            draw.rectangle(text_box, fill=(0, 0, 0, 190))
            draw.text((x, y), label, fill="white", font=font)
        Image.alpha_composite(image, overlay).convert("RGB").save(
            output_dir / image_path.name
        )


def write_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    spacing = parse_spacing(args.pixel_spacing_mm)
    if args.coco_annotation_json:
        if not args.image_dir:
            raise SystemExit("--image-dir wajib untuk mode COCO.")
        rows, previews = load_ground_truth(
            Path(args.coco_annotation_json),
            Path(args.image_dir),
            args.target_class,
            spacing,
            args.unique_source_only,
        )
    else:
        if not args.source:
            raise SystemExit("--source wajib untuk mode prediksi.")
        rows, previews = load_predictions(
            Path(args.model),
            args.source,
            args.target_class,
            args.conf,
            args.imgsz,
            args.device,
            spacing,
            args.unique_source_only,
        )
    output_csv = Path(args.output_csv)
    write_csv(rows, output_csv)
    if args.save_preview_dir:
        save_previews(
            previews,
            Path(args.save_preview_dir),
            args.border_width,
            max(0, min(255, args.fill_alpha)),
        )
    print(f"Objek terukur : {len(rows)}")
    print(f"Satuan        : {'px dan mm' if spacing else 'px/px²'}")
    print(f"CSV           : {output_csv.resolve()}")
    if args.save_preview_dir:
        print(f"Preview       : {Path(args.save_preview_dir).resolve()}")


if __name__ == "__main__":
    main()
