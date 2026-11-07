#!/bin/bash
# A3 / joint — physics losses ON from step 0 (no warmup, no ramp)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A3_joint"
OVERRIDE_ARGS=(
  --lambda_dynamics        0.05
  --lambda_ratio           0.1
  --physics_warmup_epoch   0
  --physics_ramp_epochs    0
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
