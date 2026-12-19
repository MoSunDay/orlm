#!/usr/bin/env bash
set -euo pipefail

# Turnkey 2x Tesla V100-SXM2-32GB (GPUs 0,1) final 250+ tok/s verification harness (TODO 6.1).
# Safety guard: refuses to run if GPUs 0 or 1 hold >256 MiB VRAM (protects active production/upgrade jobs).

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-${REPO_DIR}/zig-out/bin/orlm}"
QWEN4="${QWEN4:-/opt/models/Qwen4-35B-A3B-FP8}"
QWEN38="${QWEN38:-/opt/models/Qwen3.8-27B-FP8}"
QWEN38_GGUF="${QWEN38_GGUF:-/opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf}"
GL_WEIGHTS="${GL_WEIGHTS:-/root/orlm/weights/qwen4_glm54_global_loop20_40_r2.safetensors}"
PORT="${PORT:-9092}"
OUT_DIR="${REPO_DIR}/eval_results"
mkdir -p "${OUT_DIR}"

check_gpu_idle() {
  local gid="$1"
  local mem
  mem="$(nvidia-smi --id="${gid}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [ "${mem}" -gt 256 ]; then
    echo "[matrix] ABORT: GPU ${gid} is BUSY (${mem} MiB > 256 MiB). Wait for release before running TODO 6.1." >&2
    exit 10
  fi
}

check_gpu_idle 0
check_gpu_idle 1
echo "[matrix] GPUs 0 & 1 confirmed IDLE -> starting 2x V100 Qwen4-35B-A3B-FP8 250+ tok/s matrix ..."

TMP_BIN="/tmp/perf250_matrix_$$"
cp "${BIN}" "${TMP_BIN}"
trap 'rm -f "${TMP_BIN}"' EXIT

# 1. Dual-GPU TP=2 AllReduce & Vocab-Probe CRC + latency benchmark
"${TMP_BIN}" tp-bench --gpus 0,1 --iters 5000 | tee "${OUT_DIR}/perf_250_v100_tp_bench.txt"

# 2. Config A: 100% Lossless BF16 Dense + TP=2 + Volta TC + MoE v2 + MTP-8 (+ Global Loop)
GL_ARG=()
if [ -f "${GL_WEIGHTS}" ]; then
  GL_ARG=(--global-loop-weights "${GL_WEIGHTS}")
fi
python3 "${REPO_DIR}/scripts/bench_perf_250.py" \
  --bin "${TMP_BIN}" --model "${QWEN4}" --model-id "Qwen4-35B-A3B-FP8" \
  --gpus "0,1" --port "${PORT}" --mtp-draft 8 --r2-n 20 \
  --extra-args "--parallel tp --bf16-dense --mtp-draft-quant=int4" \
  "${GL_ARG[@]}" \
  --profile-json "${OUT_DIR}/perf_250_v100_cfgA_profile.json" \
  --out "${OUT_DIR}/perf_250_v100_cfgA_bf16.json"

# 3. Config B: Selective --fp8-dense=safe + TP=2 + Volta TC + MoE v2 + MTP-8 (+ Global Loop)
python3 "${REPO_DIR}/scripts/bench_perf_250.py" \
  --bin "${TMP_BIN}" --model "${QWEN4}" --model-id "Qwen4-35B-A3B-FP8" \
  --gpus "0,1" --port "${PORT}" --mtp-draft 8 --r2-n 20 \
  --extra-args "--parallel tp --fp8-dense=safe --mtp-draft-quant=int4" \
  "${GL_ARG[@]}" \
  --profile-json "${OUT_DIR}/perf_250_v100_cfgB_profile.json" \
  --out "${OUT_DIR}/perf_250_v100_cfgB_fp8safe.json"

# 4. TP=2 vs PP=2 Parity + 10K-step deadlock/NaN soak + cache_salt eviction
python3 "${REPO_DIR}/scripts/verify_tp_parity.py" \
  --bin "${TMP_BIN}" --model "${QWEN4}" --pp-gpus "0,1" --tp-gpus "0,1" \
  --port "${PORT}" --soak-tokens 10000 \
  --out "${OUT_DIR}/perf_250_v100_parity_soak.json"

# 5. Optional GPU 2 Qwen3.8 FP8 & GGUF regression (only if GPU 2 is idle)
G2_MEM="$(nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
if [ "${G2_MEM}" -le 256 ]; then
  CUDA_VISIBLE_DEVICES=2 "${TMP_BIN}" verify -m "${QWEN38}" -p "What is 17 * 23?" -n 32 --gpu 0 --cuda-graph
  if [ -f "${QWEN38_GGUF}" ]; then
    CUDA_VISIBLE_DEVICES=2 "${TMP_BIN}" verify -m "${QWEN38_GGUF}" -p "What is 17 * 23?" -n 32 --gpu 0 --cuda-graph
  fi
fi

echo "[matrix] 2x V100 250+ tok/s matrix complete! Reports in ${OUT_DIR}/"
