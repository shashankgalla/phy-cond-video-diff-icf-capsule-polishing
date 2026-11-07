#!/usr/bin/env bash
# R1c: FiLM conditioning, trains from pretrained SVD (no E0 resume).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_longT.sh"

cd "${PROJECT_ROOT}"
launch_train R1c_film_longT \
  --conditioning_mode film \
  --lambda_dynamics 0.05 \
  --lambda_ratio 0.10 \
  --physics_warmup_epoch 10 \
  --physics_ramp_epochs 5 \
  --wandb_run_name R1c_film_longT
