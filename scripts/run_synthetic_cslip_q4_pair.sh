#!/bin/bash
# Launch the controlled C-slip q4 pair:
#   GPU0: full physics (dynamics + ratio)
#   GPU1: no physics
#
# The script assumes data_synthetic_q4 has already been prepared.
# It waits for both jobs and writes logs under logs/.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
METADATA="${PROJECT_ROOT}/data_synthetic_q4/metadata.csv"
TRACK_CFG="${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default_for_controlled_c_slip_q4.yaml"

if [[ ! -f "${METADATA}" ]]; then
  echo "Missing ${METADATA}. Run: python3 scripts/prepare_synthetic_q4_dataset.py --skip_existing"
  exit 1
fi

mkdir -p "${PROJECT_ROOT}/logs"

EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BATCH_SIZE_GPU1="${BATCH_SIZE_GPU1:-${BATCH_SIZE}}"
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

echo "Synthetic q4 experiment pair"
echo "  metadata : ${METADATA}"
echo "  tracking : ${TRACK_CFG}"
echo "  epochs   : ${EPOCHS}"
echo "  batch    : gpu0=${BATCH_SIZE}  gpu1=${BATCH_SIZE_GPU1}"
echo "  eval     : ${EVAL_NUM_CLIPS} test clips"
echo "  sweep    : scenes=${SLIP_SWEEP_N_SCENES}, rpms=${SLIP_SWEEP_RPMS}, slips=${SLIP_SWEEP_SLIPS}"

(
  cd "${PROJECT_ROOT}"
  env "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES=0 \
    bash scripts/run_expt.sh synthetic_q4_A1_both \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --lambda_dynamics 0.05 \
      --lambda_ratio 0.1
) 2>&1 | tee "${PROJECT_ROOT}/logs/synthetic_q4_A1_both_gpu0.out" &
PID_BOTH=$!

(
  cd "${PROJECT_ROOT}"
  env "${COMMON_ENV[@]}" CUDA_VISIBLE_DEVICES=1 \
    bash scripts/run_expt.sh synthetic_q4_A1_none \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE_GPU1}" \
      --lambda_dynamics 0.0 \
      --lambda_ratio 0.0 \
      --lambda_temporal 0.0 \
      --lambda_disentangle 0.0 \
      --lambda_contrastive 0.0
) 2>&1 | tee "${PROJECT_ROOT}/logs/synthetic_q4_A1_none_gpu1.out" &
PID_NONE=$!

echo "Started:"
echo "  synthetic_q4_A1_both PID=${PID_BOTH} on CUDA_VISIBLE_DEVICES=0"
echo "  synthetic_q4_A1_none PID=${PID_NONE} on CUDA_VISIBLE_DEVICES=1"

wait "${PID_BOTH}"
wait "${PID_NONE}"

echo "Both synthetic q4 experiments complete."
