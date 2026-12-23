#!/bin/bash
#SBATCH --job-name=sbd-calibrate
#SBATCH --partition=low-wn
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --output=logs/event_calibration_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
exec "$HOME/.micromamba/envs/sbd-ml/bin/python" -u \
    scripts/evaluation/calibrate_validation_events.py
