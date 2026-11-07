#!/bin/bash
# A3 / two_phase — default warmup/ramp (same as A1_both).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A3_two_phase"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.1
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
