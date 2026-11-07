#!/usr/bin/env bash
set -euo pipefail
export PYTHON_BIN="${PYTHON_BIN:-python3}"

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${SUITE_DIR}/../.." && pwd)"

export CUDA_VISIBLE_DEVICES=1
export NUM_GPUS=1
export TRAIN_FRAC=0.80
export VAL_FRAC=0.20
export TEST_FRAC=0.00
export DATA_FRACTION=1.0
export RESIZE_FACTOR=1.0
export EVAL_NUM_CLIPS=all
export TRACKING_CONFIG="${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default_for_controlled_c_slip_q4.yaml"
export SLIP_SWEEP_N_SCENES="${SLIP_SWEEP_N_SCENES:-4}"
export SLIP_SWEEP_RPMS="${SLIP_SWEEP_RPMS:-10,20,30,40}"
export SLIP_SWEEP_SLIPS="${SLIP_SWEEP_SLIPS:-0.2,0.4,0.6,0.8}"
export SAMPLE_SLIPS="${SAMPLE_SLIPS:-0.1,0.5,0.85}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline

mkdir -p "${SUITE_DIR}/links/checkpoints" \
         "${SUITE_DIR}/links/eval_results" \
         "${SUITE_DIR}/links/training_logs" \
         "${SUITE_DIR}/links/split_data" \
         "${SUITE_DIR}/summaries" \
         "${SUITE_DIR}/split_data"

link_outputs() {
  local expt="$1"
  local holdout="$2"
  ln -sfn "${PROJECT_ROOT}/checkpoints/${expt}" \
    "${SUITE_DIR}/links/checkpoints/${expt}"
  ln -sfn "${PROJECT_ROOT}/eval_results/${expt}" \
    "${SUITE_DIR}/links/eval_results/${expt}"
  ln -sfn "${PROJECT_ROOT}/training_${expt}.log" \
    "${SUITE_DIR}/links/training_logs/training_${expt}.log"
  ln -sfn "${SUITE_DIR}/split_data/holdout_${holdout}" \
    "${SUITE_DIR}/links/split_data/holdout_${holdout}"
}

prepare_fold_metadata() {
  local holdout="$1"
  local fold_dir="${SUITE_DIR}/split_data/holdout_${holdout}"
  mkdir -p "${fold_dir}"
  cp "${PROJECT_ROOT}/data_synthetic_q4/metadata.csv" "${fold_dir}/metadata.csv"
  echo "${fold_dir}/metadata.csv"
}

run_job() {
  local holdout="$1"
  local expt="$2"
  local fold_meta
  fold_meta="$(prepare_fold_metadata "${holdout}")"

  if [[ -d "${PROJECT_ROOT}/checkpoints/${expt}/final" && "${ALLOW_EXISTING:-0}" != "1" ]]; then
    echo "[abort] ${expt} already has checkpoints/${expt}/final. Set ALLOW_EXISTING=1 to rerun."
    exit 2
  fi

  echo "============================================================"
  echo "  START ${expt}  holdout=${holdout}  gpu=${CUDA_VISIBLE_DEVICES}  $(date -Iseconds)"
  echo "  fold metadata: ${fold_meta}"
  echo "============================================================"

  METADATA_CSV="${fold_meta}" HOLDOUT_RPM="${holdout}" \
  bash "${PROJECT_ROOT}/scripts/run_expt.sh" "${expt}" \
    --epochs 100 \
    --batch_size 4 \
    --grad_accum 4 \
    --lr 1e-4 \
    --lr_physics_mlp 5e-4 \
    --lora_rank 32 \
    --lora_alpha 32 \
    --lambda_temporal 0.05 \
    --lambda_dynamics 0.05 \
    --lambda_ratio 0.10 \
    --lambda_disentangle 0.01 \
    --lambda_contrastive 0.01 \
    --lambda_recon 1.0 \
    --lambda_ssim 0.5 \
    --physics_warmup_epoch 10 \
    --physics_ramp_epochs 5 \
    --conditioning_mode cross_attn \
    --seed 42 \
    --wandb_run_name "${expt}"

  link_outputs "${expt}" "${holdout}"
  echo "${expt}	${holdout}	PASS	$(date -Iseconds)" >> "${SUITE_DIR}/summaries/gpu1_status.tsv"
}

cd "${PROJECT_ROOT}"
echo -e "experiment\tholdout_rpm\tstatus\tend_time" > "${SUITE_DIR}/summaries/gpu1_status.tsv"

run_job 30 synthetic_q4_A1_loso_holdout30_100_s42_gpu1
run_job 40 synthetic_q4_A1_loso_holdout40_100_s42_gpu1

echo "GPU1 synthetic q4 LOSO queue complete: $(date -Iseconds)"

