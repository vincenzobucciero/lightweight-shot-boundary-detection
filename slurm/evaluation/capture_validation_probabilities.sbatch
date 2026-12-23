#!/bin/bash
#SBATCH --job-name=sbd-capture
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/validation_capture_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$HOME/.micromamba/envs/sbd-torch/bin/python" -u \
    scripts/evaluation/capture_validation_probabilities.py \
    --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$HOME/.micromamba/envs/sbd-ml/bin/ffmpeg" \
    --ffprobe "$HOME/.micromamba/envs/sbd-ml/bin/ffprobe"
