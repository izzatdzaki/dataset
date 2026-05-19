from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_MODEL = "runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt"
DEFAULT_SOURCE = "yolo_dataset/images/test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hitung luas miom dari prediksi YOLOv8 atau anotasi ground-truth "
            "COCO segmentation. Volume, massa, dan berat hanya dihitung "
            "sebagai estimasi opsional dengan asumsi eksplisit."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path model YOLOv8 (.pt).")
    parser.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help="Path gambar tunggal, folder gambar, atau source lain yang didukung Ultralytics.",
    )
    parser.add_argument("--target-class", default="miom", help="Nama kelas target yang ingin diukur.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold prediksi.")
    parser.add_argument("--imgsz", type=int, default=416, help="Ukuran inferensi YOLOv8.")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device inferensi, misalnya cpu, 0, atau 0,1.",
    )
    parser.add_argument(
        "--output-csv",
        default="miom_measurements.csv",
        help="Path file CSV hasil pengukuran.",
    )
    parser.add_argument(
        "--save-preview-dir",
        default=None,
        help="Folder output preview gambar beranotasi ukuran miom.",
    )
    parser.add_argument(
        "--pixel-spacing-mm",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Skala pixel spacing dalam mm. Beri 1 angka untuk spacing isotropik "
            "atau 2 angka untuk [row_mm col_mm]. Tanpa ini, luas nyata tidak dihitung."
        ),
    )
    parser.add_argument(
        "--depth-mm-mode",
        choices=["none", "fixed", "same-width", "same-height", "same-minor", "same-major"],
        default="none",
        help=(
            "Mode estimasi sumbu ketiga untuk volume ellipsoid. "
            "Gunakan hanya bila ingin estimasi volume/massa/berat."
        ),
    )
    parser.add_argument(
        "--depth-mm",
        type=float,
        default=None,
        help="Nilai sumbu ketiga dalam mm jika --depth-mm-mode=fixed.",
    )
    parser.add_argument(
        "--density-g-cm3",
        type=float,
        default=None,
        help=(
            "Densitas asumsi dalam g/cm^3 untuk estimasi massa/berat. "
            "Tanpa ini, massa/berat tidak dihitung."
        ),
    )
    parser.add_argument(
        "--coco-annotation-json",
        default=None,
        help=(
            "Path file COCO JSON untuk mode ground-truth segmentation. "
            "Jika diisi, inferensi YOLOv8 tidak dijalankan."
        ),
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Folder gambar untuk mode ground-truth COCO.",
    )
    return parser.parse_args()


def require_ultralytics() -> None:
    try:
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Dependency belum lengkap. Install dulu dengan: "
            "`python3 -m pip install ultralytics`"
        ) from exc


def parse_pixel_spacing(values: list[float] | None) -> tuple[float, float] | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0], values[0]
    if len(values) == 2:
        return values[0], values[1]
    raise SystemExit("--pixel-spacing-mm hanya menerima 1 atau 2 angka.")


def compute_mask_area_px2(mask_data) -> float | None:
    if mask_data is None:
        return None
    return float((mask_data > 0.5).sum())


def polygon_area_px2(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, (x1, y1) in enumerate(points):
        x2, y2 = points[(index + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def segmentation_area_px2(segmentation) -> float | None:
    if not segmentation:
        return None
    total = 0.0
    used = False
    for segment in segmentation:
        if len(segment) < 6:
            continue
        points = [
            (float(segment[index]), float(segment[index + 1]))
            for index in range(0, len(segment), 2)
        ]
        total += polygon_area_px2(points)
        used = True
    return total if used else None


def resolve_depth_mm(
    mode: str,
    width_mm: float | None,
    height_mm: float | None,
    fixed_depth_mm: float | None,
) -> float | None:
    if mode == "none":
        return None
    if width_mm is None or height_mm is None:
        return None
    if mode == "fixed":
        return fixed_depth_mm
    if mode == "same-width":
        return width_mm
    if mode == "same-height":
        return height_mm
    if mode == "same-minor":
        return min(width_mm, height_mm)
    if mode == "same-major":
        return max(width_mm, height_mm)
    return None


def to_rgb_image(array) -> Image.Image:
    if len(array.shape) == 2:
        return Image.fromarray(array).convert("RGB")
    return Image.fromarray(array[:, :, ::-1]).convert("RGB")


def build_area_label(row: dict) -> str:
    if row.get("area_mask_mm2") is not None:
        return f"miom area={row['area_mask_mm2']:.2f} mm2"
    if row.get("area_bbox_mm2") is not None:
        return f"miom area={row['area_bbox_mm2']:.2f} mm2"
    if row.get("area_mask_px2") is not None:
        return f"miom area={row['area_mask_px2']:.0f} px2"
    return f"miom area={row['area_bbox_px2']:.0f} px2"


def draw_prediction_preview(result, rows_for_image: list[dict], output_path: Path) -> None:
    plotted = result.plot()
    image = to_rgb_image(plotted)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for row in rows_for_image:
        x1 = int(row["x1"])
        y1 = int(row["y1"])
        label = build_area_label(row)
        text_y = max(0, y1 - 14)
        draw.text(
            (x1, text_y),
            label,
            fill="white",
            font=font,
            stroke_width=2,
            stroke_fill="black",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def draw_coco_preview(image_path: Path, rows_for_image: list[dict], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()

    for row in rows_for_image:
        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])
        draw.rectangle((x1, y1, x2, y2), outline=(0, 0, 255, 255), width=3)

        for polygon in row.get("segmentation_points", []):
            if len(polygon) < 3:
                continue
            draw.line(polygon + [polygon[0]], fill=(255, 255, 0, 255), width=3)

        label = build_area_label(row)
        text_y = max(0, int(y1) - 14)
        draw.text(
            (int(x1), text_y),
            label,
            fill="white",
            font=font,
            stroke_width=2,
            stroke_fill="black",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def write_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "measurement_source",
        "image_name",
        "image_path",
        "class_name",
        "confidence",
        "annotation_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "bbox_width_px",
        "bbox_height_px",
        "area_bbox_px2",
        "area_mask_px2",
        "pixel_spacing_row_mm",
        "pixel_spacing_col_mm",
        "bbox_width_mm",
        "bbox_height_mm",
        "area_bbox_mm2",
        "area_mask_mm2",
        "depth_mode",
        "depth_mm_est",
        "volume_mm3_est",
        "volume_cm3_est",
        "density_g_cm3",
        "mass_g_est",
        "weight_g_est",
    ]
    serializable_rows = []
    for row in rows:
        serializable = {key: value for key, value in row.items() if key in fieldnames}
        serializable_rows.append(serializable)

    with output_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(serializable_rows)


def build_measurement_row(
    measurement_source: str,
    image_name: str,
    image_path: Path,
    class_name: str,
    confidence: float | None,
    annotation_id: int | None,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    area_mask_px2: float | None,
    pixel_spacing: tuple[float, float] | None,
    depth_mm_mode: str,
    depth_mm: float | None,
    density_g_cm3: float | None,
) -> dict:
    bbox_width_px = max(0.0, x2 - x1)
    bbox_height_px = max(0.0, y2 - y1)
    area_bbox_px2 = bbox_width_px * bbox_height_px

    row_spacing_mm = pixel_spacing[0] if pixel_spacing else None
    col_spacing_mm = pixel_spacing[1] if pixel_spacing else None
    bbox_width_mm = bbox_width_px * col_spacing_mm if col_spacing_mm is not None else None
    bbox_height_mm = bbox_height_px * row_spacing_mm if row_spacing_mm is not None else None
    area_factor = (row_spacing_mm * col_spacing_mm) if pixel_spacing else None
    area_bbox_mm2 = area_bbox_px2 * area_factor if area_factor is not None else None
    area_mask_mm2 = area_mask_px2 * area_factor if (area_mask_px2 is not None and area_factor is not None) else None

    depth_mm_est = resolve_depth_mm(
        mode=depth_mm_mode,
        width_mm=bbox_width_mm,
        height_mm=bbox_height_mm,
        fixed_depth_mm=depth_mm,
    )
    volume_mm3_est = None
    volume_cm3_est = None
    mass_g_est = None
    weight_g_est = None
    if depth_mm_est is not None and bbox_width_mm is not None and bbox_height_mm is not None:
        volume_mm3_est = (math.pi / 6.0) * bbox_width_mm * bbox_height_mm * depth_mm_est
        volume_cm3_est = volume_mm3_est / 1000.0
        if density_g_cm3 is not None:
            mass_g_est = volume_cm3_est * density_g_cm3
            weight_g_est = mass_g_est

    return {
        "measurement_source": measurement_source,
        "image_name": image_name,
        "image_path": str(image_path.resolve()),
        "class_name": class_name,
        "confidence": round(float(confidence), 6) if confidence is not None else None,
        "annotation_id": annotation_id,
        "x1": round(x1, 3),
        "y1": round(y1, 3),
        "x2": round(x2, 3),
        "y2": round(y2, 3),
        "bbox_width_px": round(bbox_width_px, 3),
        "bbox_height_px": round(bbox_height_px, 3),
        "area_bbox_px2": round(area_bbox_px2, 3),
        "area_mask_px2": round(area_mask_px2, 3) if area_mask_px2 is not None else None,
        "pixel_spacing_row_mm": row_spacing_mm,
        "pixel_spacing_col_mm": col_spacing_mm,
        "bbox_width_mm": round(bbox_width_mm, 3) if bbox_width_mm is not None else None,
        "bbox_height_mm": round(bbox_height_mm, 3) if bbox_height_mm is not None else None,
        "area_bbox_mm2": round(area_bbox_mm2, 3) if area_bbox_mm2 is not None else None,
        "area_mask_mm2": round(area_mask_mm2, 3) if area_mask_mm2 is not None else None,
        "depth_mode": depth_mm_mode,
        "depth_mm_est": round(depth_mm_est, 3) if depth_mm_est is not None else None,
        "volume_mm3_est": round(volume_mm3_est, 3) if volume_mm3_est is not None else None,
        "volume_cm3_est": round(volume_cm3_est, 6) if volume_cm3_est is not None else None,
        "density_g_cm3": density_g_cm3,
        "mass_g_est": round(mass_g_est, 6) if mass_g_est is not None else None,
        "weight_g_est": round(weight_g_est, 6) if weight_g_est is not None else None,
    }


def resolve_gt_rows(
    annotation_json_path: Path,
    image_dir: Path,
    target_class: str,
    pixel_spacing: tuple[float, float] | None,
    depth_mm_mode: str,
    depth_mm: float | None,
    density_g_cm3: float | None,
) -> list[dict]:
    payload = json.loads(annotation_json_path.read_text())
    categories = {
        int(item["id"]): str(item.get("name", f"class_{item['id']}"))
        for item in payload.get("categories", [])
    }
    images_by_id = {
        int(item["id"]): item
        for item in payload.get("images", [])
    }

    rows: list[dict] = []
    target_lower = target_class.strip().lower()

    for annotation in payload.get("annotations", []):
        class_name = categories.get(int(annotation["category_id"]), str(annotation["category_id"]))
        if class_name.strip().lower() != target_lower:
            continue

        image_info = images_by_id.get(int(annotation["image_id"]))
        if not image_info:
            continue

        image_name = str(image_info["file_name"])
        image_path = image_dir / image_name
        bbox = annotation.get("bbox", [])
        if len(bbox) < 4:
            continue

        x1 = float(bbox[0])
        y1 = float(bbox[1])
        x2 = x1 + float(bbox[2])
        y2 = y1 + float(bbox[3])
        area_mask_px2 = segmentation_area_px2(annotation.get("segmentation"))
        if area_mask_px2 is None and annotation.get("area") is not None:
            area_mask_px2 = float(annotation["area"])

        row = build_measurement_row(
            measurement_source="coco_segmentation_ground_truth",
            image_name=image_name,
            image_path=image_path,
            class_name=class_name,
            confidence=None,
            annotation_id=int(annotation["id"]) if annotation.get("id") is not None else None,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            area_mask_px2=area_mask_px2,
            pixel_spacing=pixel_spacing,
            depth_mm_mode=depth_mm_mode,
            depth_mm=depth_mm,
            density_g_cm3=density_g_cm3,
        )
        row["segmentation_points"] = [
            [
                (float(segment[index]), float(segment[index + 1]))
                for index in range(0, len(segment), 2)
            ]
            for segment in annotation.get("segmentation", [])
            if len(segment) >= 6
        ]
        rows.append(row)

    return rows


def main() -> None:
    args = parse_args()
    pixel_spacing = parse_pixel_spacing(args.pixel_spacing_mm)
    if args.depth_mm_mode == "fixed" and args.depth_mm is None:
        raise SystemExit("--depth-mm wajib diisi bila --depth-mm-mode=fixed.")

    if pixel_spacing:
        print(f"PixelSpacing : row={pixel_spacing[0]} mm, col={pixel_spacing[1]} mm")
    else:
        print("PixelSpacing : tidak diisi, luas nyata tidak dihitung.")

    all_rows: list[dict] = []
    preview_dir = Path(args.save_preview_dir) if args.save_preview_dir else None
    image_count = 0
    target_count = 0

    if args.coco_annotation_json:
        annotation_json_path = Path(args.coco_annotation_json)
        if not annotation_json_path.exists():
            raise SystemExit(f"COCO JSON tidak ditemukan: {annotation_json_path.resolve()}")
        if not args.image_dir:
            raise SystemExit("--image-dir wajib diisi saat memakai --coco-annotation-json.")
        image_dir = Path(args.image_dir)
        if not image_dir.exists():
            raise SystemExit(f"Folder gambar tidak ditemukan: {image_dir.resolve()}")

        print("Mode         : ground-truth COCO segmentation")
        print(f"Annotation   : {annotation_json_path.resolve()}")
        print(f"Image dir    : {image_dir.resolve()}")
        print(f"Kelas target : {args.target_class}")

        all_rows = resolve_gt_rows(
            annotation_json_path=annotation_json_path,
            image_dir=image_dir,
            target_class=args.target_class,
            pixel_spacing=pixel_spacing,
            depth_mm_mode=args.depth_mm_mode,
            depth_mm=args.depth_mm,
            density_g_cm3=args.density_g_cm3,
        )
        target_count = len(all_rows)
        image_count = len({row["image_name"] for row in all_rows})

        if preview_dir:
            rows_by_image: dict[str, list[dict]] = {}
            for row in all_rows:
                rows_by_image.setdefault(row["image_name"], []).append(row)
            for image_name, image_rows in rows_by_image.items():
                image_path = Path(image_rows[0]["image_path"])
                draw_coco_preview(image_path, image_rows, preview_dir / image_name)
    else:
        model_path = Path(args.model)
        if not model_path.exists():
            raise SystemExit(f"Model tidak ditemukan: {model_path.resolve()}")

        print("Mode         : prediksi YOLOv8")
        print(f"Model        : {model_path.resolve()}")
        print(f"Source       : {args.source}")
        print(f"Kelas target : {args.target_class}")
        print(f"Conf         : {args.conf}")
        print(f"Image size   : {args.imgsz}")
        print(f"Device       : {args.device}")

        require_ultralytics()
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        results = model.predict(
            source=args.source,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            stream=True,
            verbose=False,
        )

        target_lower = args.target_class.strip().lower()
        for result in results:
            image_count += 1
            image_rows: list[dict] = []
            boxes = result.boxes
            masks = result.masks.data.cpu().numpy() if result.masks is not None else None
            names = result.names or {}

            if boxes is None or len(boxes) == 0:
                continue

            xyxy_list = boxes.xyxy.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist() if boxes.conf is not None else [None] * len(xyxy_list)

            for index, (xyxy, cls_id, conf) in enumerate(zip(xyxy_list, cls_list, conf_list)):
                class_name = str(names.get(int(cls_id), cls_id))
                if class_name.strip().lower() != target_lower:
                    continue

                x1, y1, x2, y2 = [float(value) for value in xyxy]
                area_mask_px2 = compute_mask_area_px2(masks[index]) if masks is not None else None
                row = build_measurement_row(
                    measurement_source="yolo_prediction",
                    image_name=Path(result.path).name,
                    image_path=Path(result.path),
                    class_name=class_name,
                    confidence=float(conf) if conf is not None else None,
                    annotation_id=None,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    area_mask_px2=area_mask_px2,
                    pixel_spacing=pixel_spacing,
                    depth_mm_mode=args.depth_mm_mode,
                    depth_mm=args.depth_mm,
                    density_g_cm3=args.density_g_cm3,
                )
                all_rows.append(row)
                image_rows.append(row)
                target_count += 1

            if preview_dir and image_rows:
                draw_prediction_preview(result, image_rows, preview_dir / Path(result.path).name)

    output_csv = Path(args.output_csv)
    write_csv(all_rows, output_csv)

    print(f"Jumlah image diproses : {image_count}")
    print(f"Jumlah miom terukur   : {target_count}")
    print(f"CSV hasil             : {output_csv.resolve()}")
    if preview_dir:
        print(f"Preview dir           : {preview_dir.resolve()}")

    if not all_rows:
        print("Tidak ada data miom yang memenuhi filter.")
        return

    avg_bbox_area_px2 = sum(row["area_bbox_px2"] for row in all_rows) / len(all_rows)
    print(f"Rata-rata luas bbox   : {avg_bbox_area_px2:.2f} px2")

    mask_values_px2 = [row["area_mask_px2"] for row in all_rows if row["area_mask_px2"] is not None]
    if mask_values_px2:
        print(f"Rata-rata luas mask   : {sum(mask_values_px2) / len(mask_values_px2):.2f} px2")

    bbox_values_mm2 = [row["area_bbox_mm2"] for row in all_rows if row["area_bbox_mm2"] is not None]
    if bbox_values_mm2:
        print(f"Rata-rata luas bbox   : {sum(bbox_values_mm2) / len(bbox_values_mm2):.2f} mm2")

    mask_values_mm2 = [row["area_mask_mm2"] for row in all_rows if row["area_mask_mm2"] is not None]
    if mask_values_mm2:
        print(f"Rata-rata luas mask   : {sum(mask_values_mm2) / len(mask_values_mm2):.2f} mm2")

    volume_values = [row["volume_cm3_est"] for row in all_rows if row["volume_cm3_est"] is not None]
    if volume_values:
        print(f"Rata-rata volume est  : {sum(volume_values) / len(volume_values):.4f} cm3")


if __name__ == "__main__":
    main()
