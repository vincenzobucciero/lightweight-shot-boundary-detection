#!/bin/bash
#SBATCH --job-name=sbd-train
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/training_%j.log

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: sbatch $0 CONFIG RUN_DIR [--resume] [--stop-after-batches N]" >&2
    exit 2
fi
cd "${SLURM_SUBMIT_DIR:?}"
config="$1"
run_dir="$2"
shift 2
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec "$HOME/.micromamba/envs/sbd-torch/bin/python" -u \
    scripts/training/train_lightweight_sbd.py \
    --config "$config" \
    --run-dir "$run_dir" \
    --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$HOME/.micromamba/envs/sbd-ml/bin/ffmpeg" \
    --ffprobe "$HOME/.micromamba/envs/sbd-ml/bin/ffprobe" \
    "$@"
