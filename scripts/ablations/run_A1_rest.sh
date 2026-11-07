#!/bin/bash
# Sequentially run the three remaining A1 ablations (A1_none already done).
# Each runs to completion; failures are logged but don't halt the sweep.

set -u
export PYTHON_BIN="${PYTHON_BIN:-python3}"
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SUMMARY="${PROJECT_ROOT}/A1_summary.txt"

: > "${SUMMARY}"
echo "# A1 sweep — $(date -Iseconds)" >> "${SUMMARY}"

for name in A1_dyn_only A1_ratio_only A1_none; do
  start=$(date -Iseconds)
  echo "============================================================"
  echo "  ▶ ${name}  (start ${start})"
  echo "============================================================"

  if bash "${PROJECT_ROOT}/scripts/ablations/${name}.sh"; then
    status="PASS"
  else
    status="FAIL"
  fi
  end=$(date -Iseconds)
  printf "%-20s %s  start=%s  end=%s\n" "${name}" "${status}" "${start}" "${end}" \
      | tee -a "${SUMMARY}"
done

echo ""
echo "Summary: ${SUMMARY}"
