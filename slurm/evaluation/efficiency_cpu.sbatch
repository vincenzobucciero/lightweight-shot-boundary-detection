#!/bin/bash
#SBATCH --job-name=sbd-eff-cpu
#SBATCH --partition=low-wn
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/efficiency_cpu_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
ENV_PATH="$HOME/.micromamba/envs/sbd-ml"
exec "$ENV_PATH/bin/python" -u scripts/evaluation/measure_efficiency.py \
    --method B01 --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$ENV_PATH/bin/ffmpeg" --ffprobe "$ENV_PATH/bin/ffprobe"
