#!/bin/bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-1}"
export HF_HOME="/home/simurghnobackup/tdebnath/.temp/huggingface"

echo "=== [$(date)] Starting: $1 ==="
echo "GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv -i "$CUDA_VISIBLE_DEVICES" 2>/dev/null || true

python "$@"

echo "=== [$(date)] Completed: $1 ==="
