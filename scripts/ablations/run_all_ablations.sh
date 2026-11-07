#!/bin/bash
# ============================================================
#  run_all_ablations.sh — iterate every scripts/ablations/*.sh
#
#  Each script is launched via `bash` (not `source`) to prevent
#  environment leakage between runs. Failures are tolerated per
#  script and logged to a pass/fail summary; the sweep never
#  halts on a single failure.
#
#  Usage:
#     bash scripts/ablations/run_all_ablations.sh
#
#  Optional env:
#     ABLATION_GLOB  — shell glob to restrict which scripts run
#                      (default: "A?_*.sh")
# ============================================================

set -u
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ABL_DIR="${PROJECT_ROOT}/scripts/ablations"
GLOB_PATTERN="${ABLATION_GLOB:-A?_*.sh}"
SUMMARY="${PROJECT_ROOT}/ablation_summary.txt"

: > "${SUMMARY}"
echo "# Ablation sweep — $(date -Iseconds)" >> "${SUMMARY}"

shopt -s nullglob
cd "${ABL_DIR}"
scripts=( $(ls ${GLOB_PATTERN} 2>/dev/null | sort) )
shopt -u nullglob

if [[ ${#scripts[@]} -eq 0 ]]; then
  echo "No ablation scripts matched pattern: ${GLOB_PATTERN}"
  exit 1
fi

echo "Running ${#scripts[@]} ablation(s) from ${ABL_DIR}"
echo ""

for script in "${scripts[@]}"; do
  name="${script%.sh}"
  start=$(date -Iseconds)
  echo "============================================================"
  echo "  ▶ ${name}  (start ${start})"
  echo "============================================================"

  if bash "${ABL_DIR}/${script}"; then
    status="PASS"
  else
    status="FAIL"
  fi
  end=$(date -Iseconds)
  printf "%-20s %s  start=%s  end=%s\n" "${name}" "${status}" "${start}" "${end}" \
      | tee -a "${SUMMARY}"
done

echo ""
echo "Summary written to ${SUMMARY}"
