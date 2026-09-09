from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
MODEL_YAML = ROOT / "models" / "yolo26s-seg-p2.yaml"
PRETRAINED = ROOT.parent / "miom_segmentation_structure_upgrade" / "yolo26s-seg.pt"
DATA = ROOT.parent / "miom_segmentation_project" / "data" / "yolo_seg" / "full_dedup" / "data.yaml"
PROJECT = ROOT / "outputs" / "runs" / "segment"


def main() -> None:
    model = YOLO(str(MODEL_YAML))
    model.load(str(PRETRAINED))
    model.train(
        data=str(DATA),
        epochs=100,
        imgsz=768,
        batch=2,
        device="cpu",
        workers=4,
        patience=20,
        mask_ratio=1,
        # Moderate/default augmentation for a small medical dataset.
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=10,
        project=str(PROJECT),
        name="full_dedup_y26s_p2refine_768_mr1_100e",
        seed=42,
        deterministic=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
