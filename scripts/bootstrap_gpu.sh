#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"

command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found; install a working NVIDIA driver first." >&2; exit 1; }
nvidia-smi

export UV_CACHE_DIR="$ROOT/.uv-cache"
export TORCH_HOME="$ROOT/models/torch"
export HF_HOME="$ROOT/.cache/huggingface"

uv venv .venv --python "$PYTHON_BIN"
uv pip install --python .venv/bin/python -r requirements.txt --torch-backend=cpu
uv pip install --python .venv/bin/python --reinstall torch torchvision --index-url "$CUDA_INDEX"
uv pip install --python .venv/bin/python -e . --no-deps
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CPU-only PyTorch installed"; print(torch.__version__, torch.cuda.get_device_name(0))'
.venv/bin/python -m ruff check truthfor tests

echo "Environment ready. Check data and generate a pilot config:"
echo '.venv/bin/python -m truthfor.training.preflight --config configs/detector_v1.yaml'
