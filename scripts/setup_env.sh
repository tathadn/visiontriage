#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"

export HF_HOME="/home/simurghnobackup/tdebnath/.temp/huggingface"
export PIP_CACHE_DIR="/home/simurghnobackup/tdebnath/.temp/pip"

echo "=== Setting up venv at $VENV_DIR ==="
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install transformers>=4.49.0 peft>=0.14.0 accelerate>=1.3.0 datasets>=3.2.0
pip install trl==0.29.1
pip install bitsandbytes>=0.45.0
pip install qwen-vl-utils
pip install Pillow>=11.0.0 scikit-learn>=1.6.0 scipy>=1.15.0
pip install bert-score>=0.3.13 evaluate>=0.4.3
pip install wandb gradio>=5.0.0 pyyaml tqdm

echo "=== Verifying GPU access ==="
CUDA_VISIBLE_DEVICES=1 python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo "=== Setup complete ==="
