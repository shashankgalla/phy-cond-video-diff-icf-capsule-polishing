#!/bin/bash
# A8 / lr001 — lambda_ratio = 0.01.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A8_lr001"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.01
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
