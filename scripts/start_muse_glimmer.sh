#!/usr/bin/env bash
set -euo pipefail

# Launch ORLM Muse Glimmer 1.5 (30B INT4) + DFlash-2 MTP server on a single Tesla V100-32GB.
# Default enables --think-suppress (proven -39.9% to=self waste, +12% tok/s, 0 unclosed truncations).
# Set GLOBAL_REVIEW=1 to additionally enable Clean-KV --global-context-review for tight-budget recovery.
MODEL_DIR="${MODEL_DIR:-/opt/models/Muse-Glimmer-1.5-30B-INT4-ORLM}"
ORLM_BIN="${ORLM_BIN:-/root/orlm/zig-out/bin/orlm}"
GPU_ID="${GPU_ID:-0}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9015}"
MTP_DRAFT="${MTP_DRAFT:-15}"
THINK_SUPPRESS="${THINK_SUPPRESS:-1}"
GLOBAL_REVIEW="${GLOBAL_REVIEW:-0}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

ARGS=(
  serve
  -m "${MODEL_DIR}"
  --gpu "${GPU_ID}"
  --host "${HOST}"
  --port "${PORT}"
  --mtp-draft "${MTP_DRAFT}"
  --cuda-graph
)
if [ "${THINK_SUPPRESS}" = "1" ]; then
  ARGS+=(--think-suppress)
fi
if [ "${GLOBAL_REVIEW}" = "1" ]; then
  ARGS+=(--global-context-review)
fi
if [ -n "${EXTRA_FLAGS}" ]; then
  # shellcheck disable=SC2206
  ARGS+=(${EXTRA_FLAGS})
fi

exec "${ORLM_BIN}" "${ARGS[@]}"
