#!/usr/bin/env bash
# R1a: phys fine-tune from E0 checkpoint (narrow slip prior Beta(199.5,10.5) = dataset defaults).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_longT.sh"

cd "${PROJECT_ROOT}"
RESUME="${PROJECT_ROOT}/checkpoints/E0_longT_pretrain/final"
[[ -d "$RESUME" ]] || { echo "missing $RESUME — run E0_pretrain_longT.sh first"; exit 2; }

launch_train R1a_phys_ft_longT \
  --conditioning_mode cross_attn \
  --resume_from "${RESUME}" \
  --freeze_lora \
  --lambda_dynamics 0.05 \
  --lambda_ratio 0.10 \
  --physics_warmup_epoch 0 \
  --physics_ramp_epochs 0 \
  --wandb_run_name R1a_phys_ft_longT
