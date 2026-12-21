#!/bin/bash

#SBATCH --job-name=sbd_model_gpu
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/model_gpu_validation_%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

PYTHON="$HOME/.micromamba/envs/sbd-torch/bin/python"

echo "========== LIGHTWEIGHT SBD GPU VALIDATION =========="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Start: $(date)"

echo "========== NVIDIA DRIVER =========="

nvidia-smi \
    --query-gpu=index,name,driver_version,memory.total \
    --format=csv

"$PYTHON" -u scripts/training/validate_model_gpu.py \
    --report "logs/model_gpu_validation_${SLURM_JOB_ID}.json"

echo "End: $(date)"
echo "========== JOB COMPLETED =========="
