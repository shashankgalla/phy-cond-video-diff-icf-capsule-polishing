#!/bin/bash
# A7 / rank16 — LoRA rank = alpha = 16.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A7_rank16"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.1
  --lora_rank       16
  --lora_alpha      16
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
