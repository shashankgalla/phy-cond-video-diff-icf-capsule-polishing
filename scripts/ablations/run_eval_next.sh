#!/usr/bin/env bash
# ================================================================
#  run_eval_next.sh
#
#  End-to-end multi-seed slip-sweep for the four A1 variants
#  (none, dyn_only, ratio_only, both — all seed 42 checkpoints).
#  Each variant is evaluated with K independent generation seeds
#  and aggregated under evaluation_next/<variant>/.
#
#  Usage:
#    bash scripts/run_eval_next.sh                     # all 4 variants on GPU 0, K=5
#    GPU=1 bash scripts/run_eval_next.sh               # use GPU 1
#    K=3 bash scripts/run_eval_next.sh                 # use 3 seeds instead
#    VARIANTS="A1_both" bash scripts/run_eval_next.sh  # only one variant
# ================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ── config ──────────────────────────────────────────────────────────────
GPU="${GPU:-0}"
K="${K:-5}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/evaluation_next}"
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

# ── variant → checkpoint folder mapping (seed-42 checkpoints from the
#    A1_fullscale_100ep_20260425 suite). To run a subset, pass
#    VARIANTS="A1_both A1_ratio_only" etc.
declare -A CKPT
CKPT[A1_none]="${PROJECT_ROOT}/checkpoints/A1_none_100_s42_gpu1/final"
CKPT[A1_dyn_only]="${PROJECT_ROOT}/checkpoints/A1_dyn_only_100_s42_gpu1/final"
CKPT[A1_ratio_only]="${PROJECT_ROOT}/checkpoints/A1_ratio_only_100_strat_s42_gpu1/final"
CKPT[A1_both]="${PROJECT_ROOT}/checkpoints/A1_both_100_strat_s42_gpu0/final"
CKPT[A2_raw_scalar]="${PROJECT_ROOT}/checkpoints/A2_raw_scalar/final"
CKPT[A2_film]="${PROJECT_ROOT}/checkpoints/A2_film/final"
CKPT[A3_pretrain]="${PROJECT_ROOT}/checkpoints/A3_pretrain/final"
CKPT[A3_phys_finetune]="${PROJECT_ROOT}/checkpoints/A3_phys_finetune/final"
CKPT[A3_joint]="${PROJECT_ROOT}/checkpoints/A3_joint/final"

VARIANTS="${VARIANTS:-A1_none A1_dyn_only A1_ratio_only A1_both}"

# ── pre-flight ──────────────────────────────────────────────────────────
mkdir -p "$OUT_ROOT"
SUMMARY_TSV="${OUT_ROOT}/_status.tsv"
if [[ ! -f "$SUMMARY_TSV" ]]; then
    printf "variant\tstatus\tseeds\tend_time\toutput\n" > "$SUMMARY_TSV"
fi

echo "============================================================"
echo "  run_eval_next.sh"
echo "  GPU         : ${CUDA_VISIBLE_DEVICES}"
echo "  K (seeds)   : ${K}"
echo "  Variants    : ${VARIANTS}"
echo "  Output root : ${OUT_ROOT}"
echo "============================================================"

# ── run loop ────────────────────────────────────────────────────────────
for variant in $VARIANTS; do
    ckpt="${CKPT[$variant]:-}"
    if [[ -z "$ckpt" ]]; then
        echo "[skip] unknown variant: ${variant}" ; continue
    fi
    if [[ ! -d "$ckpt" ]]; then
        echo "[skip] missing checkpoint: ${ckpt}"
        printf "%s\tMISSING_CKPT\t%s\t%s\t%s\n" \
            "$variant" "$K" "$(date -Iseconds)" "$ckpt" >> "$SUMMARY_TSV"
        continue
    fi

    out_dir="${OUT_ROOT}/${variant}"
    mkdir -p "$out_dir"
    log_file="${out_dir}/eval_multiseed.log"

    echo ""
    echo ">>> Variant : ${variant}"
    echo ">>> Ckpt    : ${ckpt}"
    echo ">>> Out     : ${out_dir}"
    echo ">>> Log     : ${log_file}"

    set +e
    "$PYTHON_BIN" "${PROJECT_ROOT}/scripts/eval_multiseed.py" \
        --checkpoint       "$ckpt" \
        --metadata_csv     "${PROJECT_ROOT}/data/test.csv" \
        --tracking_config  "${PROJECT_ROOT}/slip_analysis/method_b_centroid_tracking/configs/default.yaml" \
        --output_dir       "$out_dir" \
        --n_eval_seeds     "$K" \
        --rpms             "$RPMS" \
        --slips            "$SLIPS" \
        --n_scenes         "$N_SCENES" \
        --num_frames       "$NUM_FRAMES" \
        --cfg_scale        "$CFG_SCALE" \
        2>&1 | tee "$log_file"
    rc=${PIPESTATUS[0]}
    set -e

    if [[ "$rc" -eq 0 ]]; then
        printf "%s\tPASS\t%s\t%s\t%s\n" \
            "$variant" "$K" "$(date -Iseconds)" "$out_dir" >> "$SUMMARY_TSV"
        echo "[done] ${variant}"
    else
        printf "%s\tFAIL_rc%d\t%s\t%s\t%s\n" \
            "$variant" "$rc" "$K" "$(date -Iseconds)" "$out_dir" >> "$SUMMARY_TSV"
        echo "[fail] ${variant} (rc=${rc}); see ${log_file}"
    fi
done

echo ""
echo "============================================================"
echo "  Done. Status table: ${SUMMARY_TSV}"
echo "============================================================"
cat "$SUMMARY_TSV"
