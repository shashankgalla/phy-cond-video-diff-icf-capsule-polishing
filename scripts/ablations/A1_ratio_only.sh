#!/bin/bash
# A1 / ratio_only — R_T ratio loss ON, dynamics OFF
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A1_ratio_only"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.0
  --lambda_ratio    0.1
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
