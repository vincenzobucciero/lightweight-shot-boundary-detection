#!/bin/bash
#SBATCH --job-name=sbd-m01-bench
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/benchmark_m01_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DECODER="$HOME/.micromamba/envs/sbd-ml/bin"
exec "$HOME/.micromamba/envs/sbd-torch/bin/python" -u scripts/evaluation/run_common_benchmark.py \
    --method M01 --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$DECODER/ffmpeg" --ffprobe "$DECODER/ffprobe" "$@"
