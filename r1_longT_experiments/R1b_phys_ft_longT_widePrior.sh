#!/usr/bin/env bash
# R1b: wide train-time slip prior Beta(50, 5); same phys-FT recipe as R1a.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_longT.sh"

cd "${PROJECT_ROOT}"
RESUME="${PROJECT_ROOT}/checkpoints/E0_longT_pretrain/final"
[[ -d "$RESUME" ]] || { echo "missing $RESUME — run E0_pretrain_longT.sh first"; exit 2; }

launch_train R1b_phys_ft_longT_widePrior \
  --conditioning_mode cross_attn \
  --resume_from "${RESUME}" \
  --freeze_lora \
  --slip_beta_a 50 \
  --slip_beta_b 5 \
  --lambda_dynamics 0.05 \
  --lambda_ratio 0.10 \
  --physics_warmup_epoch 0 \
  --physics_ramp_epochs 0 \
  --wandb_run_name R1b_phys_ft_longT_widePrior
