#!/bin/bash
# A1 / dyn_only — dynamics loss ON, ratio OFF
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A1_dyn_only"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.0
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
