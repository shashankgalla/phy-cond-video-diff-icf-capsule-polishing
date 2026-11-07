#!/bin/bash
# A6 / K32 — Fourier frequencies for S_C = 32.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A6_K32"
OVERRIDE_ARGS=(
  --lambda_dynamics     0.05
  --lambda_ratio        0.1
  --num_frequencies_sc  32
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
