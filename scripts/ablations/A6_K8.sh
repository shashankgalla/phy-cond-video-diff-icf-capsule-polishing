#!/bin/bash
# A6 / K8 — Fourier frequencies for S_C = 8.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A6_K8"
OVERRIDE_ARGS=(
  --lambda_dynamics     0.05
  --lambda_ratio        0.1
  --num_frequencies_sc  8
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
