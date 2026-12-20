#!/usr/bin/env bash
set -euo pipefail

# Deploy ORLM on node03 (2x Tesla V100-SXM2-32GB + 1x Tesla PG503-216-32GB)
# Profiles:
#   DEPLOY_PROFILE=qwen4_tp2 (default):
#     - GPUs 0,1 -> :9001 Qwen4-35B-A3B-FP8 (--parallel tp|pp, --mtp-draft 8, --adaptive-mtp, --cuda-graph)
#     - GPU  2   -> :9003 Qwen3.8-27B-FP8   (--gpu 2, --mtp-draft 3, --adaptive-mtp, --cuda-graph)
#   DEPLOY_PROFILE=qwen38_3gpu (legacy 3-instance single-GPU template on :9001/:9002/:9003)
#
# Quick rollback to PP=2:
#   PARALLEL_MODE=pp MTP_DRAFT=5 ./scripts/deploy_node03.sh root@node03
# Dry-run unit preview (touches nothing on remote host):
#   DRY_RUN=1 ./scripts/deploy_node03.sh root@node03

TARGET="${1:-root@node03}"
QWEN4_MODEL="${2:-/opt/models/Qwen4-35B-A3B-FP8}"
HOST_RAM_GB="${3:-28}"
MAX_CONTEXTS="${4:-10}"
SPILL_ROOT="${5:-/opt/orlm/spill}"

DEPLOY_PROFILE="${DEPLOY_PROFILE:-qwen4_tp2}"
SRC_DIR="${SRC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
REMOTE_DIR="${REMOTE_DIR:-/opt/orlm}"
QWEN38_MODEL="${QWEN38_MODEL:-/opt/models/Qwen3.8-27B-FP8}"
PARALLEL_MODE="${PARALLEL_MODE:-tp}"          # tp (default 250+ tok/s) | pp (1-knob rollback)
TP_ALLREDUCE="${TP_ALLREDUCE:-auto}"          # auto | zerocopy | p2p | event
FP8_DENSE_MODE="${FP8_DENSE_MODE:-off}"       # off (lossless BF16) | safe (FP8-TC Safe)
MTP_DRAFT="${MTP_DRAFT:-8}"                   # 1..8 (adaptive EMA controller auto-tunes)
MTP_DRAFT_QUANT="${MTP_DRAFT_QUANT:-int4}"    # int4 | fp8 | bf16
MAX_BATCH="${MAX_BATCH:-4}"                   # 1..6 continuous batching
GLOBAL_LOOP_WEIGHTS="${GLOBAL_LOOP_WEIGHTS:-}"
THINK_SUPPRESS="${THINK_SUPPRESS:-0}"
DRY_RUN="${DRY_RUN:-0}"

case "${PARALLEL_MODE}" in
  tp|pp) ;;
  *) echo "[deploy] ERROR: PARALLEL_MODE must be 'tp' or 'pp' (got '${PARALLEL_MODE}')" >&2; exit 2 ;;
esac
case "${FP8_DENSE_MODE}" in
  off|safe|all) ;;
  *) echo "[deploy] ERROR: FP8_DENSE_MODE must be 'off', 'safe', or 'all'" >&2; exit 2 ;;
esac

QWEN4_EXTRA_FLAGS="--parallel ${PARALLEL_MODE} --tp-allreduce ${TP_ALLREDUCE}"
QWEN4_EXTRA_FLAGS+=" --fp8-dense=${FP8_DENSE_MODE} --mtp-draft ${MTP_DRAFT} --mtp-draft-quant=${MTP_DRAFT_QUANT}"
QWEN4_EXTRA_FLAGS+=" --adaptive-mtp --cuda-graph --max-batch ${MAX_BATCH}"
if [ -n "${GLOBAL_LOOP_WEIGHTS}" ]; then
  QWEN4_EXTRA_FLAGS+=" --global-loop-weights ${GLOBAL_LOOP_WEIGHTS}"
fi
if [ "${THINK_SUPPRESS}" = "1" ]; then
  QWEN4_EXTRA_FLAGS+=" --think-suppress"
fi

if [ "${DRY_RUN}" = "1" ]; then
  echo "[deploy][DRY_RUN] target=${TARGET} profile=${DEPLOY_PROFILE} src=${SRC_DIR} -> ${REMOTE_DIR}"
  echo "[deploy][DRY_RUN] Qwen4 :9001 flags: -m ${QWEN4_MODEL} --gpus 0,1 ${QWEN4_EXTRA_FLAGS}"
  echo "[deploy][DRY_RUN] Qwen3.8 :9003 flags: -m ${QWEN38_MODEL} --gpu 2 --mtp-draft 3 --adaptive-mtp --cuda-graph --max-batch ${MAX_BATCH}"
  exit 0
fi

echo "[deploy] Syncing ORLM source (${SRC_DIR}) to ${TARGET}:${REMOTE_DIR} ..."
rsync -az --exclude 'refs' --exclude 'zig-out' --exclude '.zig-cache' --exclude '.git' --exclude 'eval_results' \
  "${SRC_DIR}/" "${TARGET}:${REMOTE_DIR}/"

echo "[deploy] Building Volta sm_70 CUDA kernels + Zig ReleaseFast binary on ${TARGET} ..."
ssh "${TARGET}" "cd ${REMOTE_DIR}/cuda && make -j16 && cd ${REMOTE_DIR} && zig build -Doptimize=ReleaseFast"

if [ "${DEPLOY_PROFILE}" = "qwen38_3gpu" ]; then
  echo "[deploy] Installing legacy 3-GPU template /etc/systemd/system/orlm@.service ..."
  ssh "${TARGET}" "cat << 'UNIT' > /etc/systemd/system/orlm@.service
[Unit]
Description=ORLM Zig+CUDA Inference Server (GPU %i)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
ExecStart=/bin/bash -c 'exec ${REMOTE_DIR}/zig-out/bin/orlm serve -m ${QWEN38_MODEL} --gpu %i --host 0.0.0.0 --port \$((9001 + %i)) --host-ram-gb ${HOST_RAM_GB} --max-contexts ${MAX_CONTEXTS} --mtp-draft 3 --adaptive-mtp --cuda-graph --max-batch ${MAX_BATCH} --spill-dir ${SPILL_ROOT}/gpu%i'
Restart=always
RestartSec=3
LimitNOFILE=65536
LimitMEMLOCK=infinity
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl stop orlm-qwen4 orlm-qwen38 orlm@0 orlm@1 orlm@2 2>/dev/null || true
systemctl enable orlm@0 orlm@1 orlm@2
systemctl start orlm@0 orlm@1 orlm@2"
  PORTS="9001 9002 9003"
else
  echo "[deploy] Installing production Qwen4 TP=${PARALLEL_MODE} (:9001) + Qwen3.8 (:9003) units ..."
  ssh "${TARGET}" "cat << 'UNIT' > /etc/systemd/system/orlm-qwen4.service
[Unit]
Description=ORLM Qwen4-35B-A3B-FP8 (2x V100 ${PARALLEL_MODE^^}, :9001)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
ExecStart=${REMOTE_DIR}/zig-out/bin/orlm serve -m ${QWEN4_MODEL} --gpus 0,1 --host 0.0.0.0 --port 9001 --host-ram-gb ${HOST_RAM_GB} --max-contexts ${MAX_CONTEXTS} --spill-dir ${SPILL_ROOT}/qwen4 ${QWEN4_EXTRA_FLAGS}
Restart=always
RestartSec=3
LimitNOFILE=65536
LimitMEMLOCK=infinity
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNIT
cat << 'UNIT' > /etc/systemd/system/orlm-qwen38.service
[Unit]
Description=ORLM Qwen3.8-27B-FP8 (GPU 2, :9003)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${REMOTE_DIR}
ExecStart=${REMOTE_DIR}/zig-out/bin/orlm serve -m ${QWEN38_MODEL} --gpu 2 --host 0.0.0.0 --port 9003 --host-ram-gb ${HOST_RAM_GB} --max-contexts ${MAX_CONTEXTS} --mtp-draft 3 --adaptive-mtp --cuda-graph --max-batch ${MAX_BATCH} --spill-dir ${SPILL_ROOT}/gpu2
Restart=always
RestartSec=3
LimitNOFILE=65536
LimitMEMLOCK=infinity
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl stop orlm@0 orlm@1 orlm@2 orlm-qwen4 orlm-qwen38 2>/dev/null || true
systemctl enable orlm-qwen4 orlm-qwen38
systemctl start orlm-qwen4 orlm-qwen38"
  PORTS="9001 9003"
fi

echo "[deploy] Waiting for ORLM endpoints (${PORTS}) to become healthy ..."
ssh "${TARGET}" "for i in \$(seq 1 90); do
  ok=0; need=0
  for p in ${PORTS}; do
    need=\$((need+1))
    if curl -sf --noproxy '*' http://127.0.0.1:\${p}/health | grep -q ok; then ok=\$((ok+1)); fi
  done
  if [ \"\${ok}\" -eq \"\${need}\" ]; then echo '[deploy] ALL ORLM INSTANCES HEALTHY!'; break; fi
  sleep 2
done
for p in ${PORTS}; do
  echo \"  port \${p}: \$(curl -s --noproxy '*' http://127.0.0.1:\${p}/health) | \$(curl -s --noproxy '*' http://127.0.0.1:\${p}/v1/models)\"
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv"
