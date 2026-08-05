#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/../.venv/bin/python"

SCENARIO="${SCENARIO:-clahe}"
EPOCHS="${EPOCHS:-100}"
IMGSZ="${IMGSZ:-640}"
MASK_RATIO="${MASK_RATIO:-2}"
BATCH="${BATCH:-2}"
PATIENCE="${PATIENCE:-25}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-4}"
RUN_TEST="${RUN_TEST:-0}"
MODEL="${MODEL:-${PROJECT_ROOT}/models/pretrained/yolov8n-seg.pt}"
MODEL_TAG="${MODEL_TAG:-yolov8n_clean}"

case "${SCENARIO}" in
  baseline|clahe|clahe_lee) ;;
  *)
    echo "SCENARIO harus baseline, clahe, atau clahe_lee."
    exit 2
    ;;
esac

if [[ "${RUN_TEST}" != "0" && "${RUN_TEST}" != "1" ]]; then
  echo "RUN_TEST hanya boleh 0 atau 1."
  exit 2
fi

DATA_YAML="${PROJECT_ROOT}/data/yolo_seg/${SCENARIO}/data.yaml"
RUN_NAME="${SCENARIO}_${MODEL_TAG}_${IMGSZ}px_mr${MASK_RATIO}_${EPOCHS}e"
RUN_DIR="${PROJECT_ROOT}/outputs/runs/segment/${RUN_NAME}"
BEST_MODEL="${RUN_DIR}/weights/best.pt"
LOG_FILE="${PROJECT_ROOT}/outputs/logs/${RUN_NAME}.log"
VAL_CSV="${PROJECT_ROOT}/outputs/reports/${RUN_NAME}_val.csv"

if [[ ! -f "${DATA_YAML}" ]]; then
  echo "Dataset belum siap: ${DATA_YAML}"
  echo "Jalankan scripts/prepare_pipeline.sh terlebih dahulu."
  exit 1
fi
if [[ -e "${RUN_DIR}" ]]; then
  echo "Run sudah ada dan tidak akan ditimpa: ${RUN_DIR}"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/outputs/logs" "${PROJECT_ROOT}/outputs/reports"
exec > >(tee "${LOG_FILE}") 2>&1
cd "${PROJECT_ROOT}"

echo "Training ${RUN_NAME}"
"${PYTHON_BIN}" scripts/train_segmentation.py \
  --data "${DATA_YAML}" \
  --model "${MODEL}" \
  --epochs "${EPOCHS}" \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --workers "${WORKERS}" \
  --patience "${PATIENCE}" \
  --mask-ratio "${MASK_RATIO}" \
  --hsv-h 0.0 \
  --hsv-s 0.0 \
  --hsv-v 0.20 \
  --degrees 5.0 \
  --translate 0.05 \
  --scale 0.25 \
  --fliplr 0.5 \
  --mosaic 0.3 \
  --close-mosaic 10 \
  --scenario "${SCENARIO}" \
  --name "${MODEL_TAG}_${IMGSZ}px_mr${MASK_RATIO}_${EPOCHS}e"

if [[ ! -f "${BEST_MODEL}" ]]; then
  echo "Training selesai tetapi best.pt tidak ditemukan: ${BEST_MODEL}"
  exit 1
fi

"${PYTHON_BIN}" scripts/evaluate_segmentation.py \
  --model "${BEST_MODEL}" \
  --data "${DATA_YAML}" \
  --split val \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --name "${RUN_NAME}_val" \
  --output-csv "${VAL_CSV}"

cp "${BEST_MODEL}" "${PROJECT_ROOT}/outputs/weights/${SCENARIO}_best.pt"

if [[ "${RUN_TEST}" == "1" ]]; then
  "${PYTHON_BIN}" scripts/evaluate_segmentation.py \
    --model "${BEST_MODEL}" \
    --data "${DATA_YAML}" \
    --split test \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --device "${DEVICE}" \
    --name "${RUN_NAME}_test" \
    --output-csv "${PROJECT_ROOT}/outputs/reports/${RUN_NAME}_test.csv"
fi

echo "best.pt: ${BEST_MODEL}"
echo "Salinan model terpilih: ${PROJECT_ROOT}/outputs/weights/${SCENARIO}_best.pt"
