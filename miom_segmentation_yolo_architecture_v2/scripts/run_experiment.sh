#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
BASE_PROJECT="$(cd -- "${PROJECT_ROOT}/../miom_segmentation_project" && pwd)"
PREV_BEST_ROOT="$(cd -- "${PROJECT_ROOT}/../miom_segmentation_structure_upgrade" && pwd)"
PYTHON_BIN="${PROJECT_ROOT}/../.venv/bin/python"
DATA_YAML="${BASE_PROJECT}/data/yolo_seg/full/data.yaml"
BEST_Y26S="${PREV_BEST_ROOT}/outputs/runs/segment/full_improved_yolo26s_640_mr2_100e/weights/best.pt"

EXPERIMENT_ID="${1:-}"
EPOCHS="${2:-100}"
RUN_TEST="${RUN_TEST:-0}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-4}"
SCENARIO="full"
SEED="42"

if [[ -z "${EXPERIMENT_ID}" ]]; then
  echo "Penggunaan: bash scripts/run_experiment.sh <experiment_id> [epochs]"
  exit 2
fi

case "${EXPERIMENT_ID}" in
  y26s_768_mr1_fullrun)
    MODEL="${PREV_BEST_ROOT}/yolo26s-seg.pt"
    MODEL_TAG="y26s_768_mr1_fullrun"
    IMGSZ="768"
    BATCH="2"
    MASK_RATIO="1"
    ;;
  y26m_640_mr2_fullrun)
    MODEL="yolo26m-seg.pt"
    MODEL_TAG="y26m_640_mr2_fullrun"
    IMGSZ="640"
    BATCH="2"
    MASK_RATIO="2"
    ;;
  y26m_768_mr1_fullrun)
    MODEL="yolo26m-seg.pt"
    MODEL_TAG="y26m_768_mr1_fullrun"
    IMGSZ="768"
    BATCH="2"
    MASK_RATIO="1"
    ;;
  y26s_best_continue_768_mr1)
    MODEL="${BEST_Y26S}"
    MODEL_TAG="y26s_best_continue_768_mr1"
    IMGSZ="768"
    BATCH="2"
    MASK_RATIO="1"
    ;;
  *)
    echo "Experiment tidak dikenal: ${EXPERIMENT_ID}"
    exit 2
    ;;
esac

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python tidak ditemukan: ${PYTHON_BIN}"
  exit 1
fi

if [[ ! -f "${DATA_YAML}" ]]; then
  echo "Dataset YAML tidak ditemukan: ${DATA_YAML}"
  exit 1
fi

if [[ "${MODEL}" != "yolo26m-seg.pt" && ! -f "${MODEL}" ]]; then
  echo "Model tidak ditemukan: ${MODEL}"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/outputs/logs" "${PROJECT_ROOT}/outputs/reports"

RUN_NAME="${SCENARIO}_${MODEL_TAG}_${EPOCHS}e"
TRAIN_PROJECT="${PROJECT_ROOT}/outputs/runs/segment"
EVAL_PROJECT="${PROJECT_ROOT}/outputs/runs/segment_eval"
TRAIN_DIR="${TRAIN_PROJECT}/${RUN_NAME}"
BEST_MODEL="${TRAIN_DIR}/weights/best.pt"
LOG_FILE="${PROJECT_ROOT}/outputs/logs/${RUN_NAME}.log"
VAL_CSV="${PROJECT_ROOT}/outputs/reports/${RUN_NAME}_val.csv"
TEST_CSV="${PROJECT_ROOT}/outputs/reports/${RUN_NAME}_test.csv"

if [[ -e "${TRAIN_DIR}" ]]; then
  echo "Run sudah ada: ${TRAIN_DIR}"
  echo "Pindahkan/hapus run lama jika ingin menjalankan ulang."
  exit 1
fi

exec > >(tee "${LOG_FILE}") 2>&1

echo "============================================================"
echo "YOLO ARCHITECTURE UPGRADE V2"
echo "============================================================"
echo "Experiment ID : ${EXPERIMENT_ID}"
echo "Model         : ${MODEL}"
echo "Epochs        : ${EPOCHS}"
echo "Image size    : ${IMGSZ}"
echo "Mask ratio    : ${MASK_RATIO}"
echo "Batch         : ${BATCH}"
echo "Device        : ${DEVICE}"
echo "Workers       : ${WORKERS}"
echo "Patience      : 0 (full run)"
echo "Train dir     : ${TRAIN_DIR}"
echo "============================================================"

echo
echo "[1/3] TRAINING"
"${PYTHON_BIN}" "${BASE_PROJECT}/scripts/train_segmentation.py" \
  --data "${DATA_YAML}" \
  --model "${MODEL}" \
  --epochs "${EPOCHS}" \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --workers "${WORKERS}" \
  --patience 0 \
  --mask-ratio "${MASK_RATIO}" \
  --project "${TRAIN_PROJECT}" \
  --scenario "${SCENARIO}" \
  --name "${MODEL_TAG}_${EPOCHS}e" \
  --seed "${SEED}"

if [[ ! -f "${BEST_MODEL}" ]]; then
  echo "best.pt tidak ditemukan: ${BEST_MODEL}"
  exit 1
fi

echo
echo "[2/3] EVALUASI VALIDATION"
"${PYTHON_BIN}" "${BASE_PROJECT}/scripts/evaluate_segmentation.py" \
  --model "${BEST_MODEL}" \
  --data "${DATA_YAML}" \
  --split val \
  --imgsz "${IMGSZ}" \
  --batch "${BATCH}" \
  --device "${DEVICE}" \
  --project "${EVAL_PROJECT}" \
  --name "${RUN_NAME}_val" \
  --output-csv "${VAL_CSV}"

if [[ "${RUN_TEST}" == "1" ]]; then
  echo
  echo "[3/3] EVALUASI TEST"
  "${PYTHON_BIN}" "${BASE_PROJECT}/scripts/evaluate_segmentation.py" \
    --model "${BEST_MODEL}" \
    --data "${DATA_YAML}" \
    --split test \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --device "${DEVICE}" \
    --project "${EVAL_PROJECT}" \
    --name "${RUN_NAME}_test" \
    --output-csv "${TEST_CSV}"
else
  echo
  echo "[3/3] TEST dilewati (set RUN_TEST=1 untuk menjalankannya)"
fi

echo
echo "Selesai."
echo "Best model : ${BEST_MODEL}"
echo "Val CSV    : ${VAL_CSV}"
if [[ "${RUN_TEST}" == "1" ]]; then
  echo "Test CSV   : ${TEST_CSV}"
fi
echo "Log        : ${LOG_FILE}"
