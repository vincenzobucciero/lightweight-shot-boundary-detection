#!/bin/bash
#SBATCH --job-name=transnet-check
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/transnet_runtime_%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"

ENV_PATH="$HOME/.micromamba/envs/sbd-transnet-gpu"
NVIDIA_PATH="$ENV_PATH/lib/python3.10/site-packages/nvidia"

CUDA_LIBS=$(find "$NVIDIA_PATH" \
    -type d -name lib | paste -sd: -)

test -n "$CUDA_LIBS"

export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ENV_PATH/bin:$NVIDIA_PATH/cuda_nvcc/bin:$PATH"

export PYTHONDONTWRITEBYTECODE=1
export TF_CPP_MIN_LOG_LEVEL=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

nvidia-smi

"$ENV_PATH/bin/python" -u \
    scripts/evaluation/validate_transnet_runtime.py
