#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$PROJECT_ROOT"

export PYTHONNOUSERSITE=1

echo "========== SBD TORCH ENVIRONMENT =========="
echo "Hostname: $(hostname)"
echo "Start: $(date)"

if [ -e "$HOME/.micromamba/envs/sbd-torch" ]; then
    echo "FAIL: sbd-torch already exists."
    exit 1
fi

echo "========== CREATING BASE ENVIRONMENT =========="

micromamba create \
    -y \
    -n sbd-torch \
    --override-channels \
    -c conda-forge \
    -f environments/sbd-torch.yml

echo "========== INSTALLING PYTORCH =========="

micromamba run -n sbd-torch python -m pip \
    --isolated install \
    --no-cache-dir \
    --only-binary=:all: \
    -r environments/requirements-torch-cu126.txt

echo "========== DEPENDENCY VALIDATION =========="

micromamba run -n sbd-torch python -m pip check

echo "========== BASIC IMPORT VALIDATION =========="

micromamba run -n sbd-torch python - <<'PY'
import sys
import numpy
import torch

print("Python:", sys.version)
print("Executable:", sys.executable)
print("NumPy:", numpy.__version__)
print("PyTorch:", torch.__version__)
print("Compiled CUDA version:", torch.version.cuda)

assert torch.__version__ == "2.14.1+cu126"
assert torch.version.cuda == "12.6"
assert numpy.__version__ == "2.2.6"

print("PASS: framework import and build validation.")
PY

echo "End: $(date)"
echo "PASS: environment installed; GPU execution not yet validated."
