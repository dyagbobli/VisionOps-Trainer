#!/bin/bash
# Repeatable HPC environment setup for the VisionOps trainer.
#
# Run on a COMPUTE node — the login node OOM-kills the torch install (~2.5 GB CUDA wheels):
#     srun --gres=gpu:1 --mem=32G --cpus-per-task=4 --time=01:00:00 --pty bash
#     cd /mnt/stor/scratch/$USER/.visionops_object-detection_mstr_
#     bash scripts/hpc_setup.sh
#
# Idempotent-ish: it recreates .venv from scratch each run so the environment is always identical.
# Override defaults via env vars, e.g.:  MODULE_PYTHON=python/3.12.1 SCRATCH_BASE=/mnt/stor/scratch/$USER
set -euo pipefail

MODULE_PYTHON="${MODULE_PYTHON:-python/3.12.1}"
SCRATCH_BASE="${SCRATCH_BASE:-/mnt/stor/scratch/$USER}"

echo ">> Loading Python module: $MODULE_PYTHON"
module load "$MODULE_PYTHON" 2>/dev/null || echo "   (module not found — falling back to system python3)"
python3 --version

# Keep pip cache + temp on scratch, never $HOME (home quota is small and OOMs mid-install).
export PIP_CACHE_DIR="$SCRATCH_BASE/.pip_cache"
export TMPDIR="$SCRATCH_BASE/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
echo ">> pip cache: $PIP_CACHE_DIR | TMPDIR: $TMPDIR"

echo ">> Creating fresh .venv"
rm -rf .venv
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python --version

echo ">> Installing torch (CUDA 12.4 wheels)"
pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 \
    --extra-index-url https://download.pytorch.org/whl/cu124

echo ">> Installing requirements (filtering Windows-only pywin32, no Linux wheel)"
grep -Ev "^pywin32" requirements.txt > requirements_linux.txt
pip install -r requirements_linux.txt
pip install -e . --no-deps
pip install "cython>=3.0.0"

echo ">> Verifying torch (cuda True expected on a GPU node):"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

echo ">> Done. Activate later with:  source .venv/bin/activate"
