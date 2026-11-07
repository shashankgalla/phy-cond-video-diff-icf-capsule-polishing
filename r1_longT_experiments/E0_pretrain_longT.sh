#!/usr/bin/env bash
# E0: long temporal span, diffusion-centric pretrain (physics dynamics/ratio off).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_longT.sh"

cd "${PROJECT_ROOT}"
launch_train E0_longT_pretrain \
  --conditioning_mode cross_attn \
  --lambda_dynamics 0.0 \
  --lambda_ratio 0.0 \
  --physics_warmup_epoch 10 \
  --physics_ramp_epochs 5 \
  --wandb_run_name E0_longT_pretrain
