#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/../.venv/bin/python"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Penggunaan:"
  echo "  bash scripts/run_improved_training.sh"
  echo
  echo "Konfigurasi bawaan:"
  echo "  YOLOv8n-Seg, 50 epoch maksimum, image size 640,"
  echo "  batch 2, mask_ratio 2, patience 30, dan augmentasi ringan."
  echo
  echo "Override melalui environment variable:"
  echo "  MODEL=yolov8s-seg.pt MODEL_TAG=yolov8s_improved \\"
  echo "    EPOCHS=50 IMGSZ=640 BATCH=2 \\"
  echo "    bash scripts/run_improved_training.sh"
  echo
  echo "Test final (jalankan hanya setelah konfigurasi dipilih):"
  echo "  EVALUATE_ONLY=1 RUN_TEST=1 bash scripts/run_improved_training.sh"
  exit 0
fi

MODEL="${MODEL:-yolov8n-seg.pt}"
MODEL_TAG="${MODEL_TAG:-yolov8n_improved1}"
EPOCHS="${EPOCHS:-50}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-2}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-4}"
PATIENCE="${PATIENCE:-30}"
MASK_RATIO="${MASK_RATIO:-2}"
SCENARIO="${SCENARIO:-full}"
RUN_TEST="${RUN_TEST:-0}"
EVALUATE_ONLY="${EVALUATE_ONLY:-0}"

# Augmentasi ringan agar ciri dan batas anatomis pada citra USG tetap realistis.
HSV_H="${HSV_H:-0.0}"
HSV_S="${HSV_S:-0.0}"
HSV_V="${HSV_V:-0.20}"
DEGREES="${DEGREES:-5.0}"
TRANSLATE="${TRANSLATE:-0.05}"
SCALE="${SCALE:-0.25}"
FLIPLR="${FLIPLR:-0.5}"
MOSAIC="${MOSAIC:-0.5}"
CLOSE_MOSAIC="${CLOSE_MOSAIC:-10}"

for VALUE_NAME in EPOCHS IMGSZ BATCH WORKERS PATIENCE MASK_RATIO; do
  VALUE="${!VALUE_NAME}"
  if ! [[ "${VALUE}" =~ ^[0-9]+$ ]]; then
    echo "${VALUE_NAME} harus berupa bilangan bulat: ${VALUE}"
    exit 2
  fi
done

if [[ "${EPOCHS}" -eq 0 || "${IMGSZ}" -eq 0 || "${BATCH}" -eq 0 ]]; then
  echo "EPOCHS, IMGSZ, dan BATCH harus lebih besar dari nol."
  exit 2
fi

for FLAG_NAME in RUN_TEST EVALUATE_ONLY; do
  FLAG_VALUE="${!FLAG_NAME}"
  if [[ "${FLAG_VALUE}" != "0" && "${FLAG_VALUE}" != "1" ]]; then
    echo "${FLAG_NAME} hanya boleh bernilai 0 atau 1."
    exit 2
  fi
done

if [[ "${EVALUATE_ONLY}" == "1" && "${RUN_TEST}" != "1" ]]; then
  echo "EVALUATE_ONLY=1 harus digunakan bersama RUN_TEST=1."
  exit 2
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python virtual environment tidak ditemukan: ${PYTHON_BIN}"
  exit 1
fi

DATA_YAML="${PROJECT_ROOT}/data/yolo_seg/${SCENARIO}/data.yaml"
if [[ ! -f "${DATA_YAML}" ]]; then
  echo "Dataset YAML tidak ditemukan: ${DATA_YAML}"
  exit 1
fi

MODEL_STEM="$(basename -- "${MODEL}")"
MODEL_STEM="${MODEL_STEM%.pt}"
RUN_BASENAME="miom_fetal_${MODEL_TAG}_${IMGSZ}px_mr${MASK_RATIO}_${EPOCHS}e"
FULL_RUN_NAME="${SCENARIO}_${RUN_BASENAME}"
TRAIN_DIR="${PROJECT_ROOT}/outputs/runs/segment/${FULL_RUN_NAME}"
BEST_MODEL="${TRAIN_DIR}/weights/best.pt"
REPORT_DIR="${PROJECT_ROOT}/outputs/reports"
LOG_DIR="${PROJECT_ROOT}/outputs/logs"
LOG_FILE="${LOG_DIR}/${FULL_RUN_NAME}.log"

if [[ "${EVALUATE_ONLY}" == "0" && -e "${TRAIN_DIR}" ]]; then
  echo "Folder training sudah ada dan tidak akan ditimpa:"
  echo "${TRAIN_DIR}"
  echo "Ubah MODEL_TAG atau pindahkan hasil lama terlebih dahulu."
  exit 1
fi

mkdir -p "${REPORT_DIR}" "${LOG_DIR}"
if [[ "${EVALUATE_ONLY}" == "1" ]]; then
  exec > >(tee -a "${LOG_FILE}") 2>&1
else
  exec > >(tee "${LOG_FILE}") 2>&1
fi

echo "============================================================"
echo "IMPROVED TRAINING SEGMENTASI MIOM"
echo "============================================================"
echo "Model          : ${MODEL}"
echo "Dataset        : ${DATA_YAML}"
echo "Epoch maksimum : ${EPOCHS}"
echo "Image size     : ${IMGSZ}"
echo "Batch          : ${BATCH}"
echo "Mask ratio     : ${MASK_RATIO}"
echo "Patience       : ${PATIENCE}"
echo "Device         : ${DEVICE}"
echo "Augmentasi     : degrees=${DEGREES}, translate=${TRANSLATE}, scale=${SCALE}"
echo "                 hsv_v=${HSV_V}, fliplr=${FLIPLR}, mosaic=${MOSAIC}"
echo "Evaluasi test  : ${RUN_TEST} (0=tidak, 1=ya)"
echo "Evaluation only: ${EVALUATE_ONLY}"
echo "Output         : ${TRAIN_DIR}"
echo "============================================================"

cd "${PROJECT_ROOT}"

VAL_NAME="${MODEL_TAG}_${IMGSZ}px_mr${MASK_RATIO}_${EPOCHS}e_val"
VAL_CSV="${REPORT_DIR}/${VAL_NAME}.csv"

if [[ "${EVALUATE_ONLY}" == "0" ]]; then
  echo
  echo "[1/2] TRAINING"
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
    --hsv-h "${HSV_H}" \
    --hsv-s "${HSV_S}" \
    --hsv-v "${HSV_V}" \
    --degrees "${DEGREES}" \
    --translate "${TRANSLATE}" \
    --scale "${SCALE}" \
    --fliplr "${FLIPLR}" \
    --mosaic "${MOSAIC}" \
    --close-mosaic "${CLOSE_MOSAIC}" \
    --scenario "${SCENARIO}" \
    --name "${RUN_BASENAME}"

  if [[ ! -f "${BEST_MODEL}" ]]; then
    echo "Training selesai tetapi best.pt tidak ditemukan:"
    echo "${BEST_MODEL}"
    exit 1
  fi

  echo
  echo "[2/2] EVALUASI VALIDATION"
  "${PYTHON_BIN}" scripts/evaluate_segmentation.py \
    --model "${BEST_MODEL}" \
    --data "${DATA_YAML}" \
    --split val \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --device "${DEVICE}" \
    --name "${VAL_NAME}" \
    --output-csv "${VAL_CSV}"
elif [[ ! -f "${BEST_MODEL}" ]]; then
  echo "Model hasil training tidak ditemukan:"
  echo "${BEST_MODEL}"
  echo "Pastikan semua konfigurasi sama dengan saat training."
  exit 1
fi

TEST_CSV=""
if [[ "${RUN_TEST}" == "1" ]]; then
  TEST_NAME="${MODEL_TAG}_${IMGSZ}px_mr${MASK_RATIO}_${EPOCHS}e_test"
  TEST_CSV="${REPORT_DIR}/${TEST_NAME}.csv"
  echo
  echo "[FINAL] EVALUASI TEST"
  "${PYTHON_BIN}" scripts/evaluate_segmentation.py \
    --model "${BEST_MODEL}" \
    --data "${DATA_YAML}" \
    --split test \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --device "${DEVICE}" \
    --name "${TEST_NAME}" \
    --output-csv "${TEST_CSV}"
fi

echo
echo "============================================================"
echo "PIPELINE SELESAI"
echo "============================================================"
echo "Model terbaik  : ${BEST_MODEL}"
if [[ "${EVALUATE_ONLY}" == "0" ]]; then
  echo "Validation CSV : ${VAL_CSV}"
fi
if [[ -n "${TEST_CSV}" ]]; then
  echo "Test CSV       : ${TEST_CSV}"
else
  echo "Test           : tidak dijalankan (gunakan RUN_TEST=1 setelah model dipilih)"
fi
echo "Log lengkap    : ${LOG_FILE}"
echo "============================================================"
