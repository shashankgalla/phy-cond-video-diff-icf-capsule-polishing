#!/bin/bash
# Compatibility wrapper; the implementation lives with the ablation scripts.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${HERE}/.." && pwd)}"
bash "${HERE}/ablations/run_expt.sh" "$@"
