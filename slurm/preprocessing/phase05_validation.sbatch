#!/bin/bash
#SBATCH --job-name=phase05_validation
#SBATCH --partition=low-wn
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/phase05_validation_%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"

DATASET_ROOT="${CLIPSHOTS_ROOT:-$HOME/datasets/clipshots}"
ENV_ROOT="${SBD_ENV_ROOT:-$HOME/.micromamba/envs/sbd-ml}"

PYTHON="$ENV_ROOT/bin/python"
FFMPEG="$ENV_ROOT/bin/ffmpeg"
FFPROBE="$ENV_ROOT/bin/ffprobe"

export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1

echo "Job ID: ${SLURM_JOB_ID}"
echo "Hostname: $(hostname)"
echo "Dataset: $DATASET_ROOT"
echo "Start: $(date)"

case "${1:-}" in

    geometry-training)

        "$PYTHON" -u scripts/dataset/inspect_display_geometry.py \
            --dataset-root "$DATASET_ROOT" \
            --ffprobe "$FFPROBE" \
            --workers "$SLURM_CPUS_PER_TASK" \
            --roles training
        ;;

    geometry-remaining)

        "$PYTHON" -u scripts/dataset/inspect_display_geometry.py \
            --dataset-root "$DATASET_ROOT" \
            --ffprobe "$FFPROBE" \
            --workers "$SLURM_CPUS_PER_TASK" \
            --roles validation supplemental test
        ;;

    benchmark)

        "$PYTHON" -u scripts/dataset/benchmark_preprocessing.py \
            --dataset-root "$DATASET_ROOT" \
            --ffmpeg "$FFMPEG" \
            --ffprobe "$FFPROBE"
        ;;

    dataset-interface)

        "$PYTHON" -u scripts/dataset/validate_dataset_interface.py \
            --dataset-root "$DATASET_ROOT" \
            --ffmpeg "$FFMPEG" \
            --ffprobe "$FFPROBE"
        ;;

    regression)

        "$PYTHON" -m unittest discover \
            -s tests/unit \
            -v
        ;;

    *)

        echo "Usage: sbatch $0 <procedure>"
        echo "Available procedures:"
        echo "  geometry-training"
        echo "  geometry-remaining"
        echo "  benchmark"
        echo "  dataset-interface"
        echo "  regression"

        exit 1
        ;;

esac

echo "End: $(date)"
echo "PASS: selected procedure completed."
