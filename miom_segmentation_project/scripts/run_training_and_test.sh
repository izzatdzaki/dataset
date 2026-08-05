#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/../.venv/bin/python"

MODEL_CHOICE="${1:-yolov8}"
EPOCHS="${2:-100}"

if [[ "${MODEL_CHOICE}" == "-h" || "${MODEL_CHOICE}" == "--help" ]]; then
  echo "Penggunaan:"
  echo "  bash scripts/run_training_and_test.sh <model> <epochs>"
  echo
  echo "Model:"
  echo "  yolov8   menggunakan yolov8n-seg.pt"
  echo "  yolo26   menggunakan yolo26n-seg.pt"
  echo
  echo "Contoh:"
  echo "  bash scripts/run_training_and_test.sh yolov8 100"
  echo "  bash scripts/run_training_and_test.sh yolo26 100"
  exit 0
fi

DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-4}"
BATCH="${BATCH:-4}"
IMGSZ="${IMGSZ:-416}"
PATIENCE="${PATIENCE:-20}"
SCENARIO="${SCENARIO:-full}"

case "${MODEL_CHOICE}" in
  yolov8)
    MODEL_FILE="${PROJECT_ROOT}/yolov8n-seg.pt"
    MODEL_TAG="yolov8"
    ;;
  yolo26)
    MODEL_FILE="${PROJECT_ROOT}/yolo26n-seg.pt"
    MODEL_TAG="yolo26"
    ;;
  *)
    echo "Model tidak dikenal: ${MODEL_CHOICE}"
    echo "Gunakan: yolov8 atau yolo26"
    exit 2
    ;;
esac

if ! [[ "${EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Epoch harus berupa bilangan bulat positif: ${EPOCHS}"
  exit 2
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python virtual environment tidak ditemukan: ${PYTHON_BIN}"
  exit 1
fi

if [[ ! -f "${MODEL_FILE}" ]]; then
  echo "Bobot pretrained tidak ditemukan: ${MODEL_FILE}"
  echo "Letakkan file model di root proyek terlebih dahulu."
  exit 1
fi

DATA_YAML="${PROJECT_ROOT}/data/yolo_seg/${SCENARIO}/data.yaml"
if [[ ! -f "${DATA_YAML}" ]]; then
  echo "Dataset YAML tidak ditemukan: ${DATA_YAML}"
  exit 1
fi

RUN_BASENAME="miom_fetal_${MODEL_TAG}_seg_final_${EPOCHS}e"
FULL_RUN_NAME="${SCENARIO}_${RUN_BASENAME}"
TRAIN_DIR="${PROJECT_ROOT}/outputs/runs/segment/${FULL_RUN_NAME}"
BEST_MODEL="${TRAIN_DIR}/weights/best.pt"
REPORT_DIR="${PROJECT_ROOT}/outputs/reports"
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
LOG_FILE="${LOG_DIR}/${FULL_RUN_NAME}.log"

if [[ -e "${TRAIN_DIR}" ]]; then
  echo "Folder training sudah ada:"
  echo "${TRAIN_DIR}"
  echo "Script dihentikan agar hasil lama tidak tertimpa."
  echo "Gunakan nama/epoch berbeda atau pindahkan run lama terlebih dahulu."
  exit 1
fi

mkdir -p "${REPORT_DIR}" "${LOG_DIR}"
exec > >(tee "${LOG_FILE}") 2>&1

echo "============================================================"
echo "PIPELINE TRAINING DAN EVALUASI SEGMENTASI"
echo "============================================================"
echo "Model          : ${MODEL_TAG}"
echo "Pretrained     : ${MODEL_FILE}"
echo "Dataset        : ${DATA_YAML}"
echo "Scenario       : ${SCENARIO}"
echo "Epoch maksimum : ${EPOCHS}"
echo "Image size     : ${IMGSZ}"
echo "Batch          : ${BATCH}"
echo "Device         : ${DEVICE}"
echo "Workers        : ${WORKERS}"
echo "Patience       : ${PATIENCE}"
echo "Output run     : ${TRAIN_DIR}"
echo "Log            : ${LOG_FILE}"
echo "============================================================"

cd "${PROJECT_ROOT}"

echo
echo "[1/3] TRAINING"
"${PYTHON_BIN}" scripts/train_segmentation.py \
  --data "${DATA_YAML}" \
  --model "${MODEL_FILE}" \
  --epochs "${EPOCHS}" \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --workers "${WORKERS}" \
  --patience "${PATIENCE}" \
  --scenario "${SCENARIO}" \
  --name "${RUN_BASENAME}"

if [[ ! -f "${BEST_MODEL}" ]]; then
  echo "Training selesai tetapi best.pt tidak ditemukan:"
  echo "${BEST_MODEL}"
  exit 1
fi

echo
echo "[2/3] EVALUASI VALIDATION"
"${PYTHON_BIN}" scripts/evaluate_segmentation.py \
  --model "${BEST_MODEL}" \
  --data "${DATA_YAML}" \
  --split val \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --name "${MODEL_TAG}_final_${EPOCHS}e_val" \
  --output-csv "${REPORT_DIR}/${MODEL_TAG}_final_${EPOCHS}e_val.csv"

echo
echo "[3/3] EVALUASI TEST"
"${PYTHON_BIN}" scripts/evaluate_segmentation.py \
  --model "${BEST_MODEL}" \
  --data "${DATA_YAML}" \
  --split test \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --name "${MODEL_TAG}_final_${EPOCHS}e_test" \
  --output-csv "${REPORT_DIR}/${MODEL_TAG}_final_${EPOCHS}e_test.csv"

echo
echo "============================================================"
echo "PIPELINE SELESAI"
echo "============================================================"
echo "Model terbaik  : ${BEST_MODEL}"
echo "Validation CSV : ${REPORT_DIR}/${MODEL_TAG}_final_${EPOCHS}e_val.csv"
echo "Test CSV       : ${REPORT_DIR}/${MODEL_TAG}_final_${EPOCHS}e_test.csv"
echo "Log lengkap    : ${LOG_FILE}"
echo "============================================================"
