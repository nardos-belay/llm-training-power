#!/usr/bin/env bash
# One-time setup on the Lambda 8x A100 instance.
set -euo pipefail

python3 -m venv .venv --system-site-packages     # reuse Lambda Stack's CUDA-enabled PyTorch
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

echo "== GPUs =="; nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv
echo "== Topology (NV12 / NVSwitch between GPUs = good) =="; nvidia-smi topo -m
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| gpus', torch.cuda.device_count(), '| nccl', torch.cuda.nccl.version())"
df -h ~ | tail -1
