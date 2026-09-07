#!/usr/bin/env bash
set -Eeuo pipefail

EPOCHS="${1:-100}"

for EXPERIMENT in \
  y26s_768_mr1_fullrun \
  y26m_640_mr2_fullrun \
  y26m_768_mr1_fullrun \
  y26s_best_continue_768_mr1
  do
  echo "============================================================"
  echo "RUNNING: ${EXPERIMENT}"
  echo "============================================================"
  bash scripts/run_experiment.sh "${EXPERIMENT}" "${EPOCHS}"
  echo
 done
