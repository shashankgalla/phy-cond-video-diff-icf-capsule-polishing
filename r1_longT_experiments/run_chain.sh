#!/usr/bin/env bash
# Chain runner for long temporal (frame_stride = 10) experiments.
#
# Requires: conda/venv activated so accelerate and PyTorch paths exist;
# METADATA_CSV + train/val/test splits beside it (SKIP splitting not called here).
#
# Behaviour:
#   - Run E0. If E0 fails: still run standalone R1c; exit with E0 code (R1a/b/d skipped).
#   - If E0 succeeds: run R1a → R1b → R1c → R1d in order.

set -euo pipefail
EXPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${EXPT_ROOT}/logs" "${EXPT_ROOT}/pids" "${EXPT_ROOT}/status"

echo "$$" > "${EXPT_ROOT}/pids/_master.pid"
rm -f "${EXPT_ROOT}/status/_summary.tsv"

set +e
bash "${EXPT_ROOT}/E0_pretrain_longT.sh"
E0_EXIT=$?

if [[ "${E0_EXIT}" -ne 0 ]]; then
  echo "[run_chain] E0 failed (${E0_EXIT}); skipping R1a, R1b, R1d; running standalone R1c."
  bash "${EXPT_ROOT}/R1c_film_longT.sh"
  rm -f "${EXPT_ROOT}/pids/_master.pid"
  exit "${E0_EXIT}"
fi

bash "${EXPT_ROOT}/R1a_phys_ft_longT.sh" || exit $?
bash "${EXPT_ROOT}/R1b_phys_ft_longT_widePrior.sh" || exit $?
bash "${EXPT_ROOT}/R1c_film_longT.sh" || exit $?
bash "${EXPT_ROOT}/R1d_phys_ft_longT_slipCFG.sh" || exit $?

rm -f "${EXPT_ROOT}/pids/_master.pid"
echo "[run_chain] All stages attempted. See logs/ and status/_summary.tsv."
