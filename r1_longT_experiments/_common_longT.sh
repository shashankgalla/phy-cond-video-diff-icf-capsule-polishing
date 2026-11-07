#!/usr/bin/env bash
# Sourced by long-T training scripts (temporal_subsample = frame_stride).
set +u

LONGT_SUITE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${LONGT_SUITE_ROOT}/.." && pwd)"
export PYTHON_BIN="${PYTHON_BIN:-python3}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_GPUS="${NUM_GPUS:-1}"

METADATA_CSV="${METADATA_CSV:-${PROJECT_ROOT}/data/metadata.csv}"
RESIZE_FACTOR="${RESIZE_FACTOR:-0.25}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE="${WANDB_MODE:-offline}"

ACCEL_CFG="${PROJECT_ROOT}/configs/accelerate_config.yaml"
if [[ "${NUM_GPUS}" -ge 2 ]]; then
  ACCEL_CFG="${PROJECT_ROOT}/configs/accelerate_config_2gpu.yaml"
fi

LOCAL_MODEL="${PROJECT_ROOT}/models/stable-video-diffusion-img2vid-xt"
if [[ -d "$LOCAL_MODEL" ]]; then
  MODEL_PATH="$LOCAL_MODEL"
else
  MODEL_PATH="stabilityai/stable-video-diffusion-img2vid-xt"
fi

LOG_DIR="${LONGT_SUITE_ROOT}/logs"
PID_DIR="${LONGT_SUITE_ROOT}/pids"
STATUS_DIR="${LONGT_SUITE_ROOT}/status"
mkdir -p "$LOG_DIR" "$PID_DIR" "$STATUS_DIR"

build_longt_extra() {
  LONGT_EXTRA=(
    --num_frames 30
    --temporal_subsample 10
    --epochs 100
    --batch_size 4
    --grad_accum 4
    --lr 1e-4
    --lr_physics_mlp 5e-4
    --weight_decay 0.01
    --warmup_steps 500
    --lora_rank 32
    --lora_alpha 32
    --ratio_loss_mode stratified
    --lambda_temporal 0.08
    --lambda_disentangle 0.01
    --lambda_contrastive 0.01
    --lambda_recon 1.0
    --lambda_ssim 0.5
    --minsnr_gamma 5.0
    --noise_aug 0.02
    --cfg_dropout 0.1
    --clips_per_sample 3
    --num_workers 4
    --log_every 10
    --save_every_epoch 5
    --resize_factor "${RESIZE_FACTOR}"
    --sample_every_epoch 5
    --sample_rpms "10,20,30,40"
    --sample_steps 25
    --eval_every_epoch 5
    --num_val_samples 9
    --cfg_scale 3.0
    --seed 42
  )
  if [[ "${USE_WANDB:-0}" == "1" ]]; then
    LONGT_EXTRA+=(--use_wandb --wandb_project "${WANDB_PROJECT:-physdiff-longT}")
  fi
}

append_status_row() {
  if [[ ! -s "${STATUS_DIR}/_summary.tsv" ]]; then
    echo -e "experiment\texit_code\tend_time" > "${STATUS_DIR}/_summary.tsv"
  fi
  printf '%s\t%s\t%s\n' "$1" "$2" "$(date -Iseconds)" >> "${STATUS_DIR}/_summary.tsv"
}

launch_train() {
  local expt_name="$1"
  shift
  mkdir -p "${PROJECT_ROOT}/checkpoints/${expt_name}"
  echo "$$" > "${PID_DIR}/${expt_name}.pid"

  build_longt_extra
  set +e +o pipefail
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" accelerate launch \
    --config_file "${ACCEL_CFG}" \
    "${PROJECT_ROOT}/src/train.py" \
    --pretrained_model "$MODEL_PATH" \
    --metadata_csv "$METADATA_CSV" \
    --output_dir "${PROJECT_ROOT}/checkpoints/${expt_name}" \
    "${LONGT_EXTRA[@]}" \
    "$@" 2>&1 | tee "${LOG_DIR}/${expt_name}.log"
  local code="${PIPESTATUS[0]}"
  set -euo pipefail
  rm -f "${PID_DIR}/${expt_name}.pid"
  append_status_row "$expt_name" "$code"
  return "$code"
}

set -uo pipefail
