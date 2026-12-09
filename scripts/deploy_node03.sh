#!/usr/bin/env bash
set -euo pipefail

# Deploy 3 independent ORLM instances on node03 (1 per Tesla V100-32GB GPU!)
# GPU 0 -> :9001, GPU 1 -> :9002, GPU 2 -> :9003
# Model: Official Qwen/Qwen3.8-27B-FP8 (Safetensors FP8 + FP8 Paged KV + OpenCoder cache_salt Host-RAM Eviction)

TARGET="${1:-root@node03}"
MODEL_PATH="${2:-/opt/models/Qwen3.8-27B-FP8}"
HOST_RAM_GB="${3:-28}"
MAX_CONTEXTS="${4:-10}"
SPILL_ROOT="${5:-/opt/orlm/spill}"

echo "[deploy] Syncing ORLM source to ${TARGET}:/opt/orlm ..."
rsync -az --exclude 'refs' --exclude 'zig-out' --exclude '.zig-cache' --exclude '.git' \
    /home/m/orlm/ "${TARGET}:/opt/orlm/"

echo "[deploy] Building CUDA kernels + Zig ReleaseFast binary on ${TARGET} ..."
ssh "${TARGET}" 'cd /opt/orlm/cuda && make -j16 && cd /opt/orlm && zig build -Doptimize=ReleaseFast'

echo "[deploy] Installing systemd template /etc/systemd/system/orlm@.service (1 instance per V100 GPU) ..."
ssh "${TARGET}" "cat << 'UNIT' > /etc/systemd/system/orlm@.service
[Unit]
Description=ORLM Zig+CUDA Inference Server (GPU %i)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/orlm
ExecStart=/bin/bash -c 'exec /opt/orlm/zig-out/bin/orlm serve -m ${MODEL_PATH} --gpu %i --host 0.0.0.0 --port \$((9001 + %i)) --host-ram-gb ${HOST_RAM_GB} --max-contexts ${MAX_CONTEXTS} --spill-dir ${SPILL_ROOT}/gpu%i'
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
systemctl stop llama-server@0 llama-server@1 llama-server@2 2>/dev/null || true
systemctl stop orlm@0 orlm@1 orlm@2 2>/dev/null || true
systemctl enable orlm@0 orlm@1 orlm@2
systemctl start orlm@0 orlm@1 orlm@2
"

echo "[deploy] Waiting for all 3 ORLM V100 instances (ports 9001, 9002, 9003) to become healthy ..."
ssh "${TARGET}" 'for i in $(seq 1 60); do
    ok=0
    for p in 9001 9002 9003; do
        if curl -sf http://127.0.0.1:${p}/health | grep -q ok; then ok=$((ok+1)); fi
    done
    if [ "${ok}" -eq 3 ]; then
        echo "[deploy] ALL 3 ORLM INSTANCES HEALTHY!"
        break
    fi
    sleep 2
done
for p in 9001 9002 9003; do
    echo "  port ${p}: $(curl -s http://127.0.0.1:${p}/health) | $(curl -s http://127.0.0.1:${p}/v1/models)"
done
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
'
