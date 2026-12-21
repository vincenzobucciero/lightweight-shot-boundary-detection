#!/usr/bin/env bash

#SBATCH --job-name=sbd-torch-gpu
#SBATCH --partition=low-gn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=logs/torch_gpu_validation_%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "========== PYTORCH GPU VALIDATION =========="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Start: $(date)"

echo "========== NVIDIA DRIVER =========="

nvidia-smi \
    --query-gpu=index,name,driver_version,memory.total \
    --format=csv

micromamba run -n sbd-torch python -u \
    scripts/training/validate_torch_gpu.py

echo "End: $(date)"
echo "========== JOB COMPLETED =========="
