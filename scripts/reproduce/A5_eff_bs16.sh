#!/bin/bash
# Reproduce A5_eff_bs16: effective batch 16 = batch_size 4 * grad_accum 4
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/../ablations/_base.sh"

EXPT_NAME="A5_eff_bs16"
OVERRIDE_ARGS=(
  --epochs 100
  --lambda_dynamics 0.05
  --lambda_ratio    0.1
  --batch_size      4
  --grad_accum      4
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
