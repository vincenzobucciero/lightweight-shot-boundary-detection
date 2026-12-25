#!/bin/bash
#SBATCH --job-name=sbd-b02-bench
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/benchmark_b02_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TF_CPP_MIN_LOG_LEVEL=1
ENV_PATH="$HOME/.micromamba/envs/sbd-transnet-gpu"
NVIDIA_PATH="$ENV_PATH/lib/python3.10/site-packages/nvidia"
CUDA_LIBS=$(find "$NVIDIA_PATH" -type d -name lib | paste -sd: -)
test -n "$CUDA_LIBS"
export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ENV_PATH/bin:$NVIDIA_PATH/cuda_nvcc/bin:$PATH"
DECODER="$HOME/.micromamba/envs/sbd-ml/bin"
exec "$ENV_PATH/bin/python" -u scripts/evaluation/run_common_benchmark.py \
    --method B02 --dataset-root "$HOME/datasets/clipshots" \
    --ffmpeg "$DECODER/ffmpeg" --ffprobe "$DECODER/ffprobe" "$@"
