#!/usr/bin/env bash
# Run full eval pipeline for every model listed in batches/gpu0_models.txt on GPU 0.
#
# Logs: logs/eval_mass/gpu0_<model>.log
#
# Usage:
#   bash scripts/eval/run_batch_gpu0.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p logs/eval_mass
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export EVAL_PERCEPTUAL_METRICS_CUDA=1
export EVAL_FVD_BOOTSTRAP="${EVAL_FVD_BOOTSTRAP:-100}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
if [[ -n "${MINICONDA_BIN:-}" ]]; then export PATH="$MINICONDA_BIN:$PATH"; fi

LIST="$ROOT/scripts/eval/batches/gpu0_models.txt"
while IFS= read -r name || [[ -n "$name" ]]; do
  [[ -z "${name// }" ]] && continue
  [[ "$name" =~ ^# ]] && continue
  md="$ROOT/final_trained_models/$name"
  if [[ ! -d "$md/final" ]]; then
    echo "[skip] missing $md/final"
    continue
  fi
  echo "==================== GPU0 $name ===================="
  PYTHONUNBUFFERED=1 python -u -m scripts.eval.cli.eval_model \
      --model_dir "$md" \
      --auto_profile \
      --output_root "$ROOT/eval" \
      --seeds 0,1,2,3,4 \
      2>&1 | tee "$ROOT/logs/eval_mass/gpu0_${name}.log"
done < "$LIST"
