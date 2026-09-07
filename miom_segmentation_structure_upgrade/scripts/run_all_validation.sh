#!/usr/bin/env bash
set -Eeuo pipefail

EPOCHS="${1:-100}"

for EXPERIMENT in \
  baseline_yolo26n_416_mr4 \
  improved_yolo26n_640_mr2 \
  improved_yolo26s_640_mr2 \
  compare_yolov8s_640_mr2
  do
  echo "============================================================"
  echo "RUNNING: ${EXPERIMENT}"
  echo "============================================================"
  bash scripts/run_experiment.sh "${EXPERIMENT}" "${EPOCHS}"
  echo
 done
