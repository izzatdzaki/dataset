#!/usr/bin/env bash
set -Eeuo pipefail

EPOCHS="${1:-100}"

for EXPERIMENT in \
  y26s_lightaug_640_mr2_fullrun \
  y26s_nomosaic_640_mr2_fullrun \
  y26s_lightaug_768_mr2_b2_fullrun
  do
  echo "============================================================"
  echo "RUNNING: ${EXPERIMENT}"
  echo "============================================================"
  bash scripts/run_experiment.sh "${EXPERIMENT}" "${EPOCHS}"
  echo
 done
