#!/bin/bash
# A6 / K16 — Fourier frequencies for S_C = 16.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A6_K16"
OVERRIDE_ARGS=(
  --lambda_dynamics     0.05
  --lambda_ratio        0.1
  --num_frequencies_sc  16
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
