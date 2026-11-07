#!/usr/bin/env bash
set -euo pipefail
export PYTHON_BIN="${PYTHON_BIN:-python3}"

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${SUITE_DIR}/../.." && pwd)"

export CUDA_VISIBLE_DEVICES=0
export NUM_GPUS=1
export SKIP_SPLITS=1
export EVAL_NUM_CLIPS=all
export SLIP_SWEEP_N_SCENES=8
export SLIP_SWEEP_RPMS="10,20,30,40"
export SLIP_SWEEP_SLIPS="0.92,0.94,0.96,0.98"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline

mkdir -p "${SUITE_DIR}/links/checkpoints" \
         "${SUITE_DIR}/links/eval_results" \
         "${SUITE_DIR}/links/training_logs" \
         "${SUITE_DIR}/summaries"

link_outputs() {
  local expt="$1"
  ln -sfn "${PROJECT_ROOT}/checkpoints/${expt}" \
    "${SUITE_DIR}/links/checkpoints/${expt}"
  ln -sfn "${PROJECT_ROOT}/eval_results/${expt}" \
    "${SUITE_DIR}/links/eval_results/${expt}"
  ln -sfn "${PROJECT_ROOT}/training_${expt}.log" \
    "${SUITE_DIR}/links/training_logs/training_${expt}.log"
}

run_job() {
  local expt="$1"
  local seed="$2"
  local dyn="$3"
  local ratio="$4"

  if [[ -d "${PROJECT_ROOT}/checkpoints/${expt}/final" && "${ALLOW_EXISTING:-0}" != "1" ]]; then
    echo "[abort] ${expt} already has checkpoints/${expt}/final. Set ALLOW_EXISTING=1 to rerun."
    exit 2
  fi

  echo "============================================================"
  echo "  START ${expt}  seed=${seed}  gpu=${CUDA_VISIBLE_DEVICES}  $(date -Iseconds)"
  echo "============================================================"

  bash "${PROJECT_ROOT}/scripts/run_expt.sh" "${expt}" \
    --epochs 100 \
    --batch_size 4 \
    --grad_accum 3 \
    --lr 1e-4 \
    --lr_physics_mlp 5e-4 \
    --lora_rank 32 \
    --lora_alpha 32 \
    --lambda_temporal 0.08 \
    --lambda_dynamics "${dyn}" \
    --lambda_ratio "${ratio}" \
    --ratio_loss_mode stratified \
    --lambda_disentangle 0.01 \
    --lambda_contrastive 0.01 \
    --lambda_recon 1.0 \
    --lambda_ssim 0.5 \
    --physics_warmup_epoch 10 \
    --physics_ramp_epochs 5 \
    --conditioning_mode cross_attn \
    --seed "${seed}"

  link_outputs "${expt}"
  echo "${expt}	PASS	$(date -Iseconds)" >> "${SUITE_DIR}/summaries/gpu0_status.tsv"
}

cd "${PROJECT_ROOT}"
echo -e "experiment	status	end_time" > "${SUITE_DIR}/summaries/gpu0_status.tsv"

run_job A1_both_100_strat_s42_gpu0 42 0.05 0.10
run_job A1_both_100_strat_s43_gpu0 43 0.05 0.10
run_job A1_both_100_strat_s44_gpu0 44 0.05 0.10

echo "GPU0 queue complete: $(date -Iseconds)"
