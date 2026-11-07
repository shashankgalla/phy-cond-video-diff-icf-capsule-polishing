#!/usr/bin/env bash
# R1d: slip-only CFG dropout (0.3) on cross-attention phys-FT from E0.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common_longT.sh"

cd "${PROJECT_ROOT}"
RESUME="${PROJECT_ROOT}/checkpoints/E0_longT_pretrain/final"
[[ -d "$RESUME" ]] || { echo "missing $RESUME — run E0_pretrain_longT.sh first"; exit 2; }

launch_train R1d_phys_ft_longT_slipCFG \
  --conditioning_mode cross_attn \
  --resume_from "${RESUME}" \
  --freeze_lora \
  --slip_cfg_dropout 0.3 \
  --lambda_dynamics 0.05 \
  --lambda_ratio 0.10 \
  --physics_warmup_epoch 0 \
  --physics_ramp_epochs 0 \
  --wandb_run_name R1d_phys_ft_longT_slipCFG
