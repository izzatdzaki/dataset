#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/../.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Virtual environment tidak ditemukan: ${PYTHON_BIN}"
  exit 1
fi

cd "${PROJECT_ROOT}"

for path in data/normalized_coco data/grouped_coco data/preprocessed data/yolo_seg; do
  if [[ -e "${path}" ]]; then
    echo "Output sudah ada dan tidak akan ditimpa: ${PROJECT_ROOT}/${path}"
    echo "Pindahkan output tersebut jika ingin membangun ulang dataset."
    exit 1
  fi
done

echo "[1/5] Normalisasi kelas dan split berbasis sumber"
"${PYTHON_BIN}" scripts/prepare_dataset.py \
  --source-dir data/source_coco \
  --normalized-dir data/normalized_coco \
  --grouped-dir data/grouped_coco \
  --seed 42

echo "[2/5] Preprocessing baseline, CLAHE, dan CLAHE+Lee"
for scenario in baseline clahe clahe_lee; do
  "${PYTHON_BIN}" scripts/preprocess_dataset.py \
    --dataset-dir data/grouped_coco \
    --output-dir data/preprocessed \
    --scenario "${scenario}" \
    --lee-window 3 \
    --clahe-clip 2.0 \
    --clahe-grid 8
done

echo "[3/5] Konversi COCO polygon ke YOLO segmentation"
for scenario in baseline clahe clahe_lee; do
  "${PYTHON_BIN}" scripts/convert_coco_to_yolo_seg.py \
    --dataset-dir "data/preprocessed/${scenario}" \
    --output-dir "data/yolo_seg/${scenario}" \
    --dataset-name "miom_fetal_${scenario}_640_mr2"
done

echo "[4/5] Audit dataset"
"${PYTHON_BIN}" scripts/audit_dataset.py \
  --grouped-dir data/grouped_coco \
  --yolo-root data/yolo_seg \
  --report reports/dataset_audit.md

echo "[5/5] Preview preprocessing"
"${PYTHON_BIN}" scripts/make_previews.py \
  --data-dir data \
  --output reports/augmentation_preview/preprocessing_comparison.jpg

echo "Dataset siap: ${PROJECT_ROOT}/data/yolo_seg"
