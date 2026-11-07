#!/bin/bash
# A1 / none — diffusion + recon only (no dynamics, no ratio)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A1_none"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.0
  --lambda_ratio    0.0
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
