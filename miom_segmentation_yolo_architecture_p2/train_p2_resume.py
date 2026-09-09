from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
LAST_CKPT = ROOT / "outputs" / "runs" / "segment" / "full_dedup_y26s_p2refine_768_mr1_100e" / "weights" / "last.pt"


def main() -> None:
    model = YOLO(str(LAST_CKPT))
    model.train(resume=True)


if __name__ == "__main__":
    main()
