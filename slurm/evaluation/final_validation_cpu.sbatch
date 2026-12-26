#!/bin/bash
#SBATCH --job-name=sbd-final-audit
#SBATCH --partition=low-wn
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/final_validation_cpu_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "$HOME/.micromamba/envs/sbd-ml/bin/python" -u scripts/evaluation/validate_final_reproducibility.py
