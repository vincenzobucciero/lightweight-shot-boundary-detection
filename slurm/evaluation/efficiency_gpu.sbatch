#!/bin/bash
#SBATCH --job-name=sbd-eff-gpu
#SBATCH --partition=low-gn
#SBATCH --gres=gpu:tesla:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/efficiency_gpu_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
DECODER="$HOME/.micromamba/envs/sbd-ml/bin"
# Sequential subprocesses, same allocation and GPU, independent framework envs.
(
    export TF_CPP_MIN_LOG_LEVEL=1
    ENV_PATH="$HOME/.micromamba/envs/sbd-transnet-gpu"
    NVIDIA_PATH="$ENV_PATH/lib/python3.10/site-packages/nvidia"
    CUDA_LIBS=$(find "$NVIDIA_PATH" -type d -name lib | paste -sd: -)
    test -n "$CUDA_LIBS"
    export LD_LIBRARY_PATH="$CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="$ENV_PATH/bin:$NVIDIA_PATH/cuda_nvcc/bin:$PATH"
    "$ENV_PATH/bin/python" -u scripts/evaluation/measure_efficiency.py \
        --method B02 --dataset-root "$HOME/datasets/clipshots" \
        --ffmpeg "$DECODER/ffmpeg" --ffprobe "$DECODER/ffprobe"
)
(
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    "$HOME/.micromamba/envs/sbd-torch/bin/python" -u scripts/evaluation/measure_efficiency.py \
        --method M01 --dataset-root "$HOME/datasets/clipshots" \
        --ffmpeg "$DECODER/ffmpeg" --ffprobe "$DECODER/ffprobe"
)
