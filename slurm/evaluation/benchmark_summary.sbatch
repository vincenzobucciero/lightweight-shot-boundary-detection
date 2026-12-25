#!/bin/bash
#SBATCH --job-name=sbd-bench-summary
#SBATCH --partition=low-wn
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/benchmark_summary_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
exec "$HOME/.micromamba/envs/sbd-ml/bin/python" -u scripts/evaluation/run_common_benchmark.py \
    --method summary --dataset-root "$HOME/datasets/clipshots" "$@"
