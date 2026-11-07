#!/bin/bash
# A2 / film — FiLM conditioning mode (RPM FiLM baseline)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A2_film"
OVERRIDE_ARGS=(
  --lambda_dynamics    0.05
  --lambda_ratio       0.1
  --conditioning_mode  film
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
