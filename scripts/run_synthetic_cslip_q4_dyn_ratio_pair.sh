#!/bin/bash
# Launch the controlled C-slip q4 ablation pair:
#   GPU1: dynamics-only physics   (lambda_dynamics=0.05, lambda_ratio=0)
#   GPU0: ratio-only physics      (lambda_dynamics=0,    lambda_ratio=0.1)
#
# The script assumes data_synthetic_q4 has already been prepared.
# Each job writes its own log under logs/.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
METADATA="${PROJECT_ROOT}/data_synthetic_q4/metadata.csv"
TRACK_CFG="${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default_for_controlled_c_slip_q4.yaml"

if [[ ! -f "${METADATA}" ]]; then
  echo "Missing ${METADATA}. Run: python3 scripts/prepare_synthetic_q4_dataset.py --skip_existing"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/logs" "${PROJECT_ROOT}/pids"

EPOCHS="${EPOCHS:-50}"
BATCH_SIZE_GPU0="${BATCH_SIZE_GPU0:-4}"
BATCH_SIZE_GPU1="${BATCH_SIZE_GPU1:-4}"
EVAL_NUM_CLIPS="${EVAL_NUM_CLIPS:-100}"
SLIP_SWEEP_N_SCENES="${SLIP_SWEEP_N_SCENES:-4}"
SLIP_SWEEP_RPMS="${SLIP_SWEEP_RPMS:-10,20,30,40}"
SLIP_SWEEP_SLIPS="${SLIP_SWEEP_SLIPS:-0.2,0.4,0.6,0.8}"
SAMPLE_SLIPS="${SAMPLE_SLIPS:-0.1,0.5,0.85}"

COMMON_ENV=(
  METADATA_CSV="${METADATA}"
  SKIP_SPLITS=1
  NUM_GPUS=1
  RESIZE_FACTOR=1.0
  DATA_FRACTION=1.0
  EVAL_NUM_CLIPS="${EVAL_NUM_CLIPS}"
  TRACKING_CONFIG="${TRACK_CFG}"
  SLIP_SWEEP_N_SCENES="${SLIP_SWEEP_N_SCENES}"
  SLIP_SWEEP_RPMS="${SLIP_SWEEP_RPMS}"
  SLIP_SWEEP_SLIPS="${SLIP_SWEEP_SLIPS}"
  SAMPLE_SLIPS="${SAMPLE_SLIPS}"
)

echo "Synthetic q4 dyn/ratio ablation pair"
echo "  metadata : ${METADATA}"
echo "  tracking : ${TRACK_CFG}"
echo "  epochs   : ${EPOCHS}"
echo "  batch    : gpu0=${BATCH_SIZE_GPU0}  gpu1=${BATCH_SIZE_GPU1}"
echo "  eval     : ${EVAL_NUM_CLIPS} test clips"
echo "  sweep    : scenes=${SLIP_SWEEP_N_SCENES}, rpms=${SLIP_SWEEP_RPMS}, slips=${SLIP_SWEEP_SLIPS}"

# GPU0: ratio-only
(
  cd "${PROJECT_ROOT}"
  env "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES=0 \
    bash scripts/run_expt.sh synthetic_q4_A1_ratio_only \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE_GPU0}" \
      --lambda_dynamics 0.0 \
      --lambda_ratio 0.1 \
      --lambda_temporal 0.0 \
      --lambda_disentangle 0.0 \
      --lambda_contrastive 0.0
) 2>&1 | tee "${PROJECT_ROOT}/logs/synthetic_q4_A1_ratio_only_gpu0.out" &
PID_RATIO=$!

# GPU1: dynamics-only
(
  cd "${PROJECT_ROOT}"
  env "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES=1 \
    bash scripts/run_expt.sh synthetic_q4_A1_dyn_only \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE_GPU1}" \
      --lambda_dynamics 0.05 \
      --lambda_ratio 0.0 \
      --lambda_temporal 0.0 \
      --lambda_disentangle 0.0 \
      --lambda_contrastive 0.0
) 2>&1 | tee "${PROJECT_ROOT}/logs/synthetic_q4_A1_dyn_only_gpu1.out" &
PID_DYN=$!

echo "Started:"
echo "  synthetic_q4_A1_ratio_only PID=${PID_RATIO} on CUDA_VISIBLE_DEVICES=0"
echo "  synthetic_q4_A1_dyn_only   PID=${PID_DYN}   on CUDA_VISIBLE_DEVICES=1"

wait "${PID_RATIO}"
wait "${PID_DYN}"

echo "Both synthetic q4 dyn/ratio ablation experiments complete."
