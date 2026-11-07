#!/bin/bash
# Repair the failed synthetic-q4 evaluation steps, then run 5-seed eval.
#
# Outputs:
#   eval_results/<experiment>/slip_analysis/          repaired Step 4
#   eval_results_5seed/<experiment>/seed_*/           5-seed test + sweep
#   logs/<experiment>_step4_repair.out
#   logs/<experiment>_5seed_eval_gpu*.out

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data_synthetic_q4"
TEST_CSV="${DATA_DIR}/test.csv"
TRACK_CFG="${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default_for_controlled_c_slip_q4.yaml"
LOG_DIR="${PROJECT_ROOT}/logs"
EVAL5_ROOT="${PROJECT_ROOT}/eval_results_5seed"

SEED_LIST="${SEED_LIST:-0,1,2,3,4}"
SLIP_SWEEP_N_SCENES="${SLIP_SWEEP_N_SCENES:-4}"
SLIP_SWEEP_RPMS="${SLIP_SWEEP_RPMS:-10,20,30,40}"
SLIP_SWEEP_SLIPS="${SLIP_SWEEP_SLIPS:-0.2,0.4,0.6,0.8}"
NUM_FRAMES="${NUM_FRAMES:-30}"
RESIZE_FACTOR="${RESIZE_FACTOR:-1.0}"
MIN_TRACK_LENGTH="${MIN_TRACK_LENGTH:-3}"
N_BOOTSTRAP="${N_BOOTSTRAP:-1000}"
CFG_SCALE="${CFG_SCALE:-3.0}"
SKIP_FID="${SKIP_FID:-0}"

mkdir -p "${LOG_DIR}" "${EVAL5_ROOT}"

if [[ ! -f "${TEST_CSV}" ]]; then
  echo "Missing ${TEST_CSV}"
  exit 1
fi

if [[ ! -f "${TRACK_CFG}" ]]; then
  echo "Missing ${TRACK_CFG}"
  exit 1
fi

run_step4() {
  local expt="$1"
  local gpu="$2"
  local eval_dir="${PROJECT_ROOT}/eval_results/${expt}"
  local log_file="${LOG_DIR}/${expt}_step4_repair.out"

  if [[ ! -d "${eval_dir}/generated_videos" ]]; then
    echo "Missing generated videos: ${eval_dir}/generated_videos"
    return 1
  fi

  echo "[step4] ${expt} on GPU ${gpu}"
  (
    cd "${PROJECT_ROOT}"
    CUDA_VISIBLE_DEVICES="${gpu}" python3 scripts/physics_slip_eval.py \
      --generated_dir   "${eval_dir}/generated_videos" \
      --metadata_csv    "${TEST_CSV}" \
      --tracking_config "${TRACK_CFG}" \
      --output_dir      "${eval_dir}/slip_analysis" \
      --min_track_length "${MIN_TRACK_LENGTH}"
  ) 2>&1 | tee "${log_file}"
}

run_5seed() {
  local expt="$1"
  local gpu="$2"
  local ckpt="${PROJECT_ROOT}/checkpoints/${expt}/final"
  local out_dir="${EVAL5_ROOT}/${expt}"
  local log_file="${LOG_DIR}/${expt}_5seed_eval_gpu${gpu}.out"
  local extra_args=()

  if [[ "${SKIP_FID}" == "1" ]]; then
    extra_args+=(--skip_fid)
  fi

  if [[ ! -d "${ckpt}" ]]; then
    echo "Missing checkpoint: ${ckpt}"
    return 1
  fi

  echo "[5seed] ${expt} on GPU ${gpu}"
  (
    cd "${PROJECT_ROOT}"
    CUDA_VISIBLE_DEVICES="${gpu}" python3 scripts/eval_multiseed.py \
      --checkpoint       "${ckpt}" \
      --metadata_csv     "${TEST_CSV}" \
      --tracking_config  "${TRACK_CFG}" \
      --output_dir       "${out_dir}" \
      --seed_list        "${SEED_LIST}" \
      --rpms             "${SLIP_SWEEP_RPMS}" \
      --slips            "${SLIP_SWEEP_SLIPS}" \
      --n_scenes         "${SLIP_SWEEP_N_SCENES}" \
      --num_frames       "${NUM_FRAMES}" \
      --resize_factor    "${RESIZE_FACTOR}" \
      --cfg_scale        "${CFG_SCALE}" \
      --min_track_length "${MIN_TRACK_LENGTH}" \
      --n_bootstrap      "${N_BOOTSTRAP}" \
      "${extra_args[@]}"
  ) 2>&1 | tee "${log_file}"
}

echo "Synthetic q4 evaluation repair + 5-seed run"
echo "  data      : ${TEST_CSV}"
echo "  tracking  : ${TRACK_CFG}"
echo "  seeds     : ${SEED_LIST}"
echo "  sweep     : scenes=${SLIP_SWEEP_N_SCENES}, rpms=${SLIP_SWEEP_RPMS}, slips=${SLIP_SWEEP_SLIPS}"
echo "  output    : ${EVAL5_ROOT}"
echo

run_step4 synthetic_q4_A1_both 0 &
PID_STEP4_BOTH=$!
run_step4 synthetic_q4_A1_none 1 &
PID_STEP4_NONE=$!
wait "${PID_STEP4_BOTH}"
wait "${PID_STEP4_NONE}"

echo
echo "Step 4 repaired. Starting 5-seed evaluations."

run_5seed synthetic_q4_A1_both 0 &
PID_5_BOTH=$!
run_5seed synthetic_q4_A1_none 1 &
PID_5_NONE=$!
wait "${PID_5_BOTH}"
wait "${PID_5_NONE}"

echo
echo "Done."
echo "  Step 4 logs: ${LOG_DIR}/synthetic_q4_A1_*_step4_repair.out"
echo "  5-seed logs: ${LOG_DIR}/synthetic_q4_A1_*_5seed_eval_gpu*.out"
echo "  5-seed outputs: ${EVAL5_ROOT}/synthetic_q4_A1_both and synthetic_q4_A1_none"
