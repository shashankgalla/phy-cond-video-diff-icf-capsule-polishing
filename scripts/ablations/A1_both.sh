#!/bin/bash
# A1 / both — both dynamics and R_T ratio losses (full physics)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A1_both"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.1
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
