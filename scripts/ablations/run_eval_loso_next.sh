#!/usr/bin/env bash
# ================================================================
#  run_eval_loso_next.sh
#
#  End-to-end multi-seed evaluation for A1 leave-one-speed-out runs.
#  Same evaluator as run_eval_next.sh, but each fold uses its own
#  fold-local held-out test CSV from experiment_suites/A1_loso_*.
#
#  Usage:
#    bash scripts/run_eval_loso_next.sh
#    GPU=1 FOLDS="holdout30 holdout40" bash scripts/run_eval_loso_next.sh
#    K=3 bash scripts/run_eval_loso_next.sh
# ================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ── config ──────────────────────────────────────────────────────────────
GPU="${GPU:-0}"
K="${K:-5}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/evaluation_loso_next}"
SUITE_DIR="${SUITE_DIR:-${PROJECT_ROOT}/experiment_suites/A1_loso_100ep_20260426}"
N_SCENES="${N_SCENES:-8}"
RPMS="${RPMS:-10,20,30,40}"
SLIPS="${SLIPS:-0.92,0.94,0.96,0.98}"
NUM_FRAMES="${NUM_FRAMES:-30}"
CFG_SCALE="${CFG_SCALE:-3.0}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── fold → checkpoint / held-out test split mapping ─────────────────────
declare -A CKPT
declare -A META
declare -A HELDOUT

CKPT[holdout10]="${PROJECT_ROOT}/checkpoints/A1_loso_holdout10_100_strat_s42_gpu0/final"
CKPT[holdout20]="${PROJECT_ROOT}/checkpoints/A1_loso_holdout20_100_strat_s42_gpu0/final"
CKPT[holdout30]="${PROJECT_ROOT}/checkpoints/A1_loso_holdout30_100_strat_s42_gpu1/final"
CKPT[holdout40]="${PROJECT_ROOT}/checkpoints/A1_loso_holdout40_100_strat_s42_gpu1/final"

META[holdout10]="${SUITE_DIR}/split_data/holdout_10/test.csv"
META[holdout20]="${SUITE_DIR}/split_data/holdout_20/test.csv"
META[holdout30]="${SUITE_DIR}/split_data/holdout_30/test.csv"
META[holdout40]="${SUITE_DIR}/split_data/holdout_40/test.csv"

HELDOUT[holdout10]="10"
HELDOUT[holdout20]="20"
HELDOUT[holdout30]="30"
HELDOUT[holdout40]="40"

FOLDS="${FOLDS:-holdout10 holdout20 holdout30 holdout40}"

# Optional passthrough flags for faster reruns/debugging.
EXTRA_FLAGS=()
if [[ "${REUSE_VIDEOS:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--reuse_videos)
fi
if [[ "${SKIP_TEST_EVAL:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--skip_test_eval)
fi
if [[ "${SKIP_SWEEP:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--skip_sweep)
fi
if [[ "${SKIP_FID:-0}" == "1" ]]; then
    EXTRA_FLAGS+=(--skip_fid)
fi

# ── pre-flight ──────────────────────────────────────────────────────────
mkdir -p "$OUT_ROOT"
SUMMARY_TSV="${OUT_ROOT}/_status.tsv"
if [[ ! -f "$SUMMARY_TSV" ]]; then
    printf "fold\tholdout_rpm\tstatus\tseeds\tend_time\tmetadata_csv\toutput\n" > "$SUMMARY_TSV"
fi

echo "============================================================"
echo "  run_eval_loso_next.sh"
echo "  GPU         : ${CUDA_VISIBLE_DEVICES}"
echo "  K (seeds)   : ${K}"
echo "  Folds       : ${FOLDS}"
echo "  Suite       : ${SUITE_DIR}"
echo "  Output root : ${OUT_ROOT}"
echo "============================================================"

# ── run loop ────────────────────────────────────────────────────────────
for fold in $FOLDS; do
    ckpt="${CKPT[$fold]:-}"
    meta="${META[$fold]:-}"
    heldout="${HELDOUT[$fold]:-}"

    if [[ -z "$ckpt" || -z "$meta" || -z "$heldout" ]]; then
        echo "[skip] unknown fold: ${fold}" ; continue
    fi
    if [[ ! -d "$ckpt" ]]; then
        echo "[skip] missing checkpoint: ${ckpt}"
        printf "%s\t%s\tMISSING_CKPT\t%s\t%s\t%s\t%s\n" \
            "$fold" "$heldout" "$K" "$(date -Iseconds)" "$meta" "$ckpt" >> "$SUMMARY_TSV"
        continue
    fi
    if [[ ! -f "$meta" ]]; then
        echo "[skip] missing held-out metadata: ${meta}"
        printf "%s\t%s\tMISSING_META\t%s\t%s\t%s\t%s\n" \
            "$fold" "$heldout" "$K" "$(date -Iseconds)" "$meta" "$OUT_ROOT/$fold" >> "$SUMMARY_TSV"
        continue
    fi

    out_dir="${OUT_ROOT}/${fold}"
    mkdir -p "$out_dir"
    log_file="${out_dir}/eval_multiseed.log"

    echo ""
    echo ">>> Fold    : ${fold}  (heldout RPM=${heldout})"
    echo ">>> Ckpt    : ${ckpt}"
    echo ">>> Metadata: ${meta}"
    echo ">>> Out     : ${out_dir}"
    echo ">>> Log     : ${log_file}"

    set +e
    "$PYTHON_BIN" "${PROJECT_ROOT}/scripts/eval_multiseed.py" \
        --checkpoint       "$ckpt" \
        --metadata_csv     "$meta" \
        --tracking_config  "${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default.yaml" \
        --output_dir       "$out_dir" \
        --n_eval_seeds     "$K" \
        --rpms             "$RPMS" \
        --slips            "$SLIPS" \
        --n_scenes         "$N_SCENES" \
        --num_frames       "$NUM_FRAMES" \
        --cfg_scale        "$CFG_SCALE" \
        "${EXTRA_FLAGS[@]}" \
        2>&1 | tee "$log_file"
    rc=${PIPESTATUS[0]}
    set -e

    if [[ "$rc" -eq 0 ]]; then
        printf "%s\t%s\tPASS\t%s\t%s\t%s\t%s\n" \
            "$fold" "$heldout" "$K" "$(date -Iseconds)" "$meta" "$out_dir" >> "$SUMMARY_TSV"
        echo "[done] ${fold}"
    else
        printf "%s\t%s\tFAIL_rc%d\t%s\t%s\t%s\t%s\n" \
            "$fold" "$heldout" "$rc" "$K" "$(date -Iseconds)" "$meta" "$out_dir" >> "$SUMMARY_TSV"
        echo "[fail] ${fold} (rc=${rc}); see ${log_file}"
    fi
done

echo ""
echo "============================================================"
echo "  Done. Status table: ${SUMMARY_TSV}"
echo "============================================================"
cat "$SUMMARY_TSV"
