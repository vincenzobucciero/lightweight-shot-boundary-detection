#!/bin/bash

#SBATCH --job-name=sbd_real_validation
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/real_model_validation_%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

PYTHON="$HOME/.micromamba/envs/sbd-torch/bin/python"
MEDIA="$HOME/.micromamba/envs/sbd-ml/bin"

echo "========== REAL CLIPSHOTS MODEL VALIDATION =========="
echo "Job ID: $SLURM_JOB_ID"
echo "Hostname: $(hostname)"
echo "Start: $(date)"

"$PYTHON" -u scripts/training/validate_real_model.py \
    --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$MEDIA/ffmpeg" \
    --ffprobe "$MEDIA/ffprobe" \
    --report "logs/real_model_validation_${SLURM_JOB_ID}.json"

echo "End: $(date)"
echo "========== JOB COMPLETED =========="
