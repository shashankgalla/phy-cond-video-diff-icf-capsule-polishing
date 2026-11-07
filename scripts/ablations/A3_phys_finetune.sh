#!/bin/bash
# A3 / phys_finetune — two-step:
#   1) A3_pretrain: 50 ep diffusion/recon only (no physics losses).
#   2) A3_phys_finetune: 50 ep with dynamics + ratio, LoRA frozen,
#      resuming from the pretrain checkpoint.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "${HERE}/_base.sh"
PROJECT_ROOT="$(cd "${HERE}/../.." && pwd)"

# ── Stage 1: diffusion-only pretrain ─────────────────────────────────────────
PRETRAIN_NAME="A3_pretrain"
PRETRAIN_ARGS=(
  --epochs 50
  --batch_size 1 --grad_accum 4
  --lr 1e-4 --lr_physics_mlp 5e-4
  --lora_rank 32 --lora_alpha 32
  --lambda_dynamics 0.0 --lambda_ratio 0.0
  --lambda_temporal 0.08
  --lambda_disentangle 0.01 --lambda_contrastive 0.01
  --lambda_recon 1.0 --lambda_ssim 0.5
  --physics_warmup_epoch 10 --physics_ramp_epochs 5
  --conditioning_mode cross_attn
  --seed 42
)
bash "${HERE}/../run_expt.sh" "${PRETRAIN_NAME}" "${PRETRAIN_ARGS[@]}"

# ── Stage 2: physics fine-tune with LoRA frozen ──────────────────────────────
FINETUNE_NAME="A3_phys_finetune"
RESUME_CKPT="${PROJECT_ROOT}/checkpoints/${PRETRAIN_NAME}/final"
FT_ARGS=(
  --epochs 50
  --batch_size 1 --grad_accum 4
  --lr 1e-4 --lr_physics_mlp 5e-4
  --lora_rank 32 --lora_alpha 32
  --lambda_dynamics 0.05 --lambda_ratio 0.1
  --lambda_temporal 0.08
  --lambda_disentangle 0.01 --lambda_contrastive 0.01
  --lambda_recon 1.0 --lambda_ssim 0.5
  --physics_warmup_epoch 0 --physics_ramp_epochs 0
  --conditioning_mode cross_attn
  --seed 42
  --resume_from "${RESUME_CKPT}"
  --freeze_lora
)
bash "${HERE}/../run_expt.sh" "${FINETUNE_NAME}" "${FT_ARGS[@]}"
