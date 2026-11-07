#!/usr/bin/env bash
set -euo pipefail
export PYTHON_BIN="${PYTHON_BIN:-python3}"

SUITE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${SUITE_DIR}/../.." && pwd)"

mkdir -p "${SUITE_DIR}/logs" "${SUITE_DIR}/pids"

cd "${PROJECT_ROOT}"

setsid nohup bash "${SUITE_DIR}/scripts/queue_gpu0.sh" \
  > "${SUITE_DIR}/logs/gpu0_queue.out" 2>&1 < /dev/null &
echo "$!" > "${SUITE_DIR}/pids/gpu0_queue.pid"

setsid nohup bash "${SUITE_DIR}/scripts/queue_gpu1.sh" \
  > "${SUITE_DIR}/logs/gpu1_queue.out" 2>&1 < /dev/null &
echo "$!" > "${SUITE_DIR}/pids/gpu1_queue.pid"

echo "Started synthetic q4 LOSO queues:"
echo "  GPU0 queue PID=$(cat "${SUITE_DIR}/pids/gpu0_queue.pid")"
echo "  GPU1 queue PID=$(cat "${SUITE_DIR}/pids/gpu1_queue.pid")"
echo "  Logs: ${SUITE_DIR}/logs/gpu{0,1}_queue.out"
