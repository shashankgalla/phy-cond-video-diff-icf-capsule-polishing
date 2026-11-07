#!/bin/bash
# ============================================================
#  run_expt.sh — Generic single-experiment launcher
#
#  Usage:
#    bash scripts/run_expt.sh <experiment_name> [extra train.py args...]
#
#  Example:
#    bash scripts/run_expt.sh normal_50ep --epochs 50 --data_fraction 0.2
#    bash scripts/run_expt.sh lora_r16     --epochs 50 --lora_rank 16
#
#  Per-experiment outputs:
#    checkpoints/<experiment_name>/   — model checkpoints, samples
#    eval_results/<experiment_name>/  — evaluation CSVs and plots
#    training_<experiment_name>.log   — full training log
#
#  Environment variables:
#    METADATA_CSV   — metadata CSV to split/use (default: data/metadata.csv)
#    HOLDOUT_RPM   — RPM to hold out (default: "none" = mix all speeds)
#    TRAIN_FRAC    — train split fraction  (default: 0.70)
#    VAL_FRAC      — val   split fraction  (default: 0.20)
#    TEST_FRAC     — test  split fraction  (default: 0.10)
#    DATA_FRACTION — fraction of clips to use during training (default: 1.0)
#    NUM_GPUS      — number of GPUs (default: 2)
#    RESIZE_FACTOR — dataset resize factor passed to train/eval (default: 0.25)
#    TRACKING_CONFIG — YOLO/tracking config for generated-video physics eval
# ============================================================

set -euo pipefail

# ── argument handling ─────────────────────────────────────────────────────────
if [[ $# -lt 1 ]]; then
    echo "Usage: bash scripts/run_expt.sh <experiment_name> [extra train.py args...]"
    exit 1
fi

EXPT_NAME="$1"
shift          # remaining args passed verbatim to train.py

# ── paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
CKPT_DIR="${PROJECT_ROOT}/checkpoints/${EXPT_NAME}"
EVAL_DIR="${PROJECT_ROOT}/eval_results/${EXPT_NAME}"
LOG_FILE="${PROJECT_ROOT}/training_${EXPT_NAME}.log"

# ── hyper-parameters via env ──────────────────────────────────────────────────
HOLDOUT_RPM="${HOLDOUT_RPM:-none}"   # "none" = mix all speeds; "30" = hold out speed 30
TRAIN_FRAC="${TRAIN_FRAC:-0.70}"
VAL_FRAC="${VAL_FRAC:-0.20}"
TEST_FRAC="${TEST_FRAC:-0.10}"
DATA_FRACTION="${DATA_FRACTION:-1.0}"
NUM_GPUS="${NUM_GPUS:-2}"
EVAL_NUM_CLIPS="${EVAL_NUM_CLIPS:-50}"  # integer or "all"
PYTHON_BIN="${PYTHON_BIN:-python3}"
METADATA_CSV="${METADATA_CSV:-${PROJECT_ROOT}/data/metadata.csv}"
RESIZE_FACTOR="${RESIZE_FACTOR:-0.25}"
TRACKING_CONFIG="${TRACKING_CONFIG:-${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default.yaml}"
SAMPLE_SLIPS="${SAMPLE_SLIPS:-0.95}"

if [[ "${METADATA_CSV}" != /* ]]; then
    METADATA_CSV="${PROJECT_ROOT}/${METADATA_CSV}"
fi
SPLIT_DIR="$(cd "$(dirname "${METADATA_CSV}")" && pwd)"
METADATA_CSV="${SPLIT_DIR}/$(basename "${METADATA_CSV}")"
SPLIT_TEST_CSV="${SPLIT_DIR}/test.csv"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

# ── GPU & compute env ─────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export TORCHELASTIC_ENABLE_FILE_BASED_ERRORS=1

# ── accelerate config ─────────────────────────────────────────────────────────
if [[ "$NUM_GPUS" -ge 2 ]]; then
    ACCEL_CFG="${PROJECT_ROOT}/configs/accelerate_config_2gpu.yaml"
else
    ACCEL_CFG="${PROJECT_ROOT}/configs/accelerate_config.yaml"
fi

# ── model ─────────────────────────────────────────────────────────────────────
LOCAL_MODEL="${PROJECT_ROOT}/models/stable-video-diffusion-img2vid-xt"
if [ -d "$LOCAL_MODEL" ]; then
    MODEL_PATH="$LOCAL_MODEL"
else
    MODEL_PATH="stabilityai/stable-video-diffusion-img2vid-xt"
fi

# ─────────────────────────────────────────────────────────────────────────────
echo "============================================================"
echo "  Experiment : ${EXPT_NAME}"
echo "  Checkpoints: ${CKPT_DIR}"
echo "  Eval output: ${EVAL_DIR}"
echo "  Metadata   : ${METADATA_CSV}"
echo "  Holdout RPM: ${HOLDOUT_RPM}"
echo "  Split       : train=${TRAIN_FRAC} val=${VAL_FRAC} test=${TEST_FRAC}"
echo "  Data frac   : ${DATA_FRACTION}"
echo "  Resize      : ${RESIZE_FACTOR}"
echo "  Tracking cfg: ${TRACKING_CONFIG}"
echo "  Eval clips  : ${EVAL_NUM_CLIPS}"
echo "  GPUs        : ${NUM_GPUS}  (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "============================================================"

mkdir -p "${CKPT_DIR}" "${EVAL_DIR}"

# ── Step 1: build splits ──────────────────────────────────────────────────────
echo ""
if [[ "${SKIP_SPLITS:-0}" == "1" ]]; then
    echo ">>> [1/5] Reusing existing data splits (SKIP_SPLITS=1)"
else
    echo ">>> [1/5] Building data splits (holdout_rpm=${HOLDOUT_RPM}) ..."
    "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/make_splits.py" \
        --metadata_csv  "${METADATA_CSV}" \
        --holdout_rpm   "${HOLDOUT_RPM}" \
        --train         "${TRAIN_FRAC}" \
        --val           "${VAL_FRAC}" \
        --test          "${TEST_FRAC}" \
        --force
fi

# ── Step 2: training ──────────────────────────────────────────────────────────
echo ""
echo ">>> [2/5] Launching training with accelerate (${NUM_GPUS} GPU(s)) ..."
accelerate launch \
    --config_file "${ACCEL_CFG}" \
    "${PROJECT_ROOT}/src/train.py" \
    --pretrained_model      "$MODEL_PATH" \
    --metadata_csv          "${METADATA_CSV}" \
    --output_dir            "${CKPT_DIR}" \
    --batch_size            1 \
    --grad_accum            4 \
    --lr                    1e-4 \
    --lr_physics_mlp        5e-4 \
    --weight_decay          0.01 \
    --warmup_steps          500 \
    --lora_rank             32 \
    --lora_alpha            32 \
    --lambda_monotonic      0.05 \
    --lambda_dynamics       0.05 \
    --physics_warmup_epoch  10 \
    --physics_ramp_epochs   5 \
    --lambda_disentangle    0.01 \
    --lambda_contrastive    0.01 \
    --lambda_recon          1.0 \
    --lambda_ssim           0.5 \
    --minsnr_gamma          5.0 \
    --noise_aug             0.02 \
    --cfg_dropout           0.1 \
    --output_width          0 \
    --output_height         0 \
    --resize_factor         "${RESIZE_FACTOR}" \
    --num_frames            30 \
    --clips_per_sample      3 \
    --data_fraction         "${DATA_FRACTION}" \
    --num_workers           4 \
    --log_every             10 \
    --save_every_epoch      5 \
    --use_wandb \
    --wandb_project         "physdiff-polish-${EXPT_NAME}" \
    --sample_every_epoch    5 \
    --sample_rpms           "10,20,30,40" \
    --sample_slips          "${SAMPLE_SLIPS}" \
    --sample_steps          25 \
    --cfg_scale             3.0 \
    --eval_every_epoch      5 \
    --num_val_samples       9 \
    --seed                  42 \
    "$@" 2>&1 | tee "${LOG_FILE}"

# ── Step 3: evaluation ────────────────────────────────────────────────────────
echo ""
echo ">>> [3/5] Running evaluation on test split ..."
if [[ "${EVAL_NUM_CLIPS}" == "all" ]]; then
    if [[ -f "${SPLIT_TEST_CSV}" ]]; then
        TEST_LINES=$(wc -l < "${SPLIT_TEST_CSV}")
        NUM_CLIPS_EVAL=$(( TEST_LINES - 1 ))
    else
        NUM_CLIPS_EVAL=50
        echo "[warn] ${SPLIT_TEST_CSV} not found; falling back to num_clips=${NUM_CLIPS_EVAL}"
    fi
else
    NUM_CLIPS_EVAL="${EVAL_NUM_CLIPS}"
fi

# Evaluation runs single-process (no need for multi-GPU)
accelerate launch \
    --num_processes 1 \
    --config_file "${PROJECT_ROOT}/configs/accelerate_config.yaml" \
    "${PROJECT_ROOT}/scripts/eval_videos.py" \
    --checkpoint    "${CKPT_DIR}/final" \
    --metadata_csv  "${METADATA_CSV}" \
    --output_dir    "${EVAL_DIR}" \
    --num_frames    30 \
    --num_clips     "${NUM_CLIPS_EVAL}" \
    --rpms          "10,20,30,40" \
    --resize_factor "${RESIZE_FACTOR}" \
    --cfg_scale     3.0 2>&1 | tee -a "${LOG_FILE}"

echo ""
echo ">>> [4/5] Physics slip validation ..."
python "${PROJECT_ROOT}/scripts/physics_slip_eval.py" \
    --generated_dir   "${EVAL_DIR}/generated_videos" \
    --metadata_csv    "${SPLIT_TEST_CSV}" \
    --tracking_config "${TRACKING_CONFIG}" \
    --output_dir      "${EVAL_DIR}/slip_analysis" 2>&1 | tee -a "${LOG_FILE}" || echo "[warn] slip validation failed; continuing"

echo ""
echo ">>> [5/5] Slip-controllability sweep (N scenes x RPM grid x S_C grid) ..."
SLIP_SWEEP_N_SCENES="${SLIP_SWEEP_N_SCENES:-8}"
SLIP_SWEEP_RPMS="${SLIP_SWEEP_RPMS:-10,20,30,40}"
SLIP_SWEEP_SLIPS="${SLIP_SWEEP_SLIPS:-0.92,0.94,0.96,0.98}"
python "${PROJECT_ROOT}/scripts/slip_sweep_eval.py" \
    --checkpoint       "${CKPT_DIR}/final" \
    --metadata_csv     "${SPLIT_TEST_CSV}" \
    --tracking_config  "${TRACKING_CONFIG}" \
    --output_dir       "${EVAL_DIR}/slip_sweep" \
    --n_scenes         "${SLIP_SWEEP_N_SCENES}" \
    --rpms             "${SLIP_SWEEP_RPMS}" \
    --slips            "${SLIP_SWEEP_SLIPS}" \
    --num_frames       30 \
    --resize_factor    "${RESIZE_FACTOR}" \
    --cfg_scale        3.0 2>&1 | tee -a "${LOG_FILE}" || echo "[warn] slip sweep failed; continuing"

echo ""
echo "============================================================"
echo "  Done!  Results saved to: ${EVAL_DIR}"
echo "    • per-clip eval   : ${EVAL_DIR}/results.csv            (+ CIs: psnr/ssim/lpips/fvd/rdc/crc)"
echo "    • slip validation : ${EVAL_DIR}/slip_analysis/slip_analysis_summary.json"
echo "    • slip sweep      : ${EVAL_DIR}/slip_sweep/slip_sweep_summary.json"
echo "============================================================"
