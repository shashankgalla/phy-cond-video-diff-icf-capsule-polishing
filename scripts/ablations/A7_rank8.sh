#!/bin/bash
# A7 / rank8 — LoRA rank = alpha = 8.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"

EXPT_NAME="A7_rank8"
OVERRIDE_ARGS=(
  --lambda_dynamics 0.05
  --lambda_ratio    0.1
  --lora_rank       8
  --lora_alpha      8
)
bash "${HERE}/../run_expt.sh" "${EXPT_NAME}" "${BASE_ARGS[@]}" "${OVERRIDE_ARGS[@]}"
