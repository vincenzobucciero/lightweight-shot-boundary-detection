#!/bin/bash
#SBATCH --job-name=clipshots_extract
#SBATCH --partition=low-wn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=02:00:00

set -euo pipefail

echo "========== CLIPSHOTS SELECTIVE EXTRACTION =========="
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: $(hostname)"
echo "Start: $(date)"
echo "Repository checkpoint: $(git rev-parse HEAD)"

SECONDS=0
python3 -u scripts/dataset/extract_clipshots.py "$@" --execute
echo "Elapsed seconds: $SECONDS"
echo "End: $(date)"
echo "========== JOB COMPLETED =========="
