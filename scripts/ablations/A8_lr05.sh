#!/bin/bash
# A8 / lr05 — lambda_ratio = 0.5.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A8_lr05"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.5
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
