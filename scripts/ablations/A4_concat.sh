#!/bin/bash
# A4 / concat — shared MLP on [rpm, S_C] → single token.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A4_concat"
OVERRIDE_ARGS=(
  --lambda_dynamics    0.05
  --lambda_ratio       0.1
  --physics_encoding   concat
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
