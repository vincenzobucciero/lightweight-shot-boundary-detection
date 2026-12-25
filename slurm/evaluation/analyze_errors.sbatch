#!/bin/bash
#SBATCH --job-name=sbd-errors
#SBATCH --partition=low-wn
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/error_analysis_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
exec "$HOME/.micromamba/envs/sbd-ml/bin/python" -u scripts/evaluation/analyze_errors.py
