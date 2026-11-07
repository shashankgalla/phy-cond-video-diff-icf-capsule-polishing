#!/usr/bin/env bash
# Evaluate the 2 long-temporal models assigned to GPU 1.
# Uses --auto_profile (infers frame_stride=10 from "longT" in folder name).
# Single seed (user: "no need to run 5 seeds, whatever model gives we can report it").
#
# Usage:
#   bash scripts/eval/run_longT_gpu1.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p logs/eval_mass
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export EVAL_PERCEPTUAL_METRICS_CUDA=1
export EVAL_FVD_BOOTSTRAP="${EVAL_FVD_BOOTSTRAP:-100}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
if [[ -n "${MINICONDA_BIN:-}" ]]; then export PATH="$MINICONDA_BIN:$PATH"; fi

MODELS=(
  R1c_film_longT
  R1d_phys_ft_longT_slipCFG
)

for name in "${MODELS[@]}"; do
  md="$ROOT/final_trained_models/$name"
  if [[ ! -d "$md/final" ]]; then
    echo "[skip] missing $md/final"
    continue
  fi
  echo "==================== GPU1 longT $name ===================="
  PYTHONUNBUFFERED=1 python -u -m scripts.eval.cli.eval_model \
      --model_dir "$md" \
      --auto_profile \
      --output_root "$ROOT/eval" \
      --seeds 0 \
      2>&1 | tee "$ROOT/logs/eval_mass/gpu1_${name}.log"
done
