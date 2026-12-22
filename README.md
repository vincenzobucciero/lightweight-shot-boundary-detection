# Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection

**Architecture Design, Training and Comparative Evaluation**

![Status](https://img.shields.io/badge/Status-Under%20Development-orange)
![Language](https://img.shields.io/badge/Language-Python-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red)
![Dataset](https://img.shields.io/badge/Dataset-ClipShots-green)
![Computing](https://img.shields.io/badge/Computing-HPC%20%2F%20SLURM-purple)

## Overview

Shot Boundary Detection (SBD) is a fundamental task in video
analysis that consists of identifying transitions between
consecutive shots.

Accurate shot boundary detection supports several multimedia
applications, including video indexing, content-based retrieval,
video summarization and keyframe extraction.

This project investigates the design, implementation and training
of a lightweight spatiotemporal deep learning architecture for
detecting both abrupt and gradual shot transitions.

Unlike a benchmark-only study, the primary contribution of this
project is the development of a custom neural network, followed
by its experimental evaluation against established approaches.

## Research Question

Can a lightweight spatiotemporal deep learning architecture
achieve a competitive trade-off between shot boundary detection
accuracy and computational efficiency?

## Project Objectives

- Design and implement a custom deep learning architecture
  for video shot boundary detection.
- Investigate spatial and temporal feature extraction.
- Detect both hard cuts and gradual transitions.
- Train the proposed model using the ClipShots dataset.
- Evaluate the model on the complete official test set,
  subject to dataset availability and integrity validation.
- Compare detection performance against established baselines.
- Analyze computational efficiency and resource consumption.
- Ensure experimental reproducibility.

## Proposed Approach

The initial architecture candidate combines a shared
lightweight spatial CNN, explicit temporal embedding
differences and a noncausal Temporal Convolutional Network.

    RGB video frames
          |
    Shared spatial CNN
          |
    Frame embeddings and absolute embedding differences
          |
    Temporal feature fusion
          |
    Noncausal residual TCN
          |
    Independent hard-cut and gradual-transition logits
          |
    Core extraction and video-level stitching
          |
    Temporal event postprocessing
          |
    Shot boundaries

| Architecture property | Initial candidate |
|---|---|
| Input resolution | 64 x 36 RGB |
| Temporal window | 256 frames |
| Temporal core | 131 frames |
| Frame embedding dimension | 128 |
| Temporal feature dimension | 64 |
| TCN dilations | 1, 2, 4, 8, 16 |
| Raw-frame receptive field | 126 frames |
| Trainable parameters | 183,474 (verified implementation) |
| MAC per input window | 893,943,808 (analytical) |

The two output channels represent independent hard-cut
and gradual-transition logits. Training uses masked
binary cross-entropy with logits.

The initial architecture has been implemented in PyTorch.
The actual trainable parameter count matches the analytical design.

Synthetic CPU and CUDA tests verified forward and backward
execution, masked loss, virtual-frame isolation and numerical
equivalence between full-sequence and stitched-window logits.

Real-video development integration, optimizer updates, checkpoint
resumption, smoke training and two bounded pilots have passed.
Full training is in progress; final comparative evaluation is pending.

See [Model architecture](docs/MODEL_ARCHITECTURE.md).

## Comparative Evaluation

The proposed architecture will be evaluated against two
established shot boundary detection approaches.

| Method | Approach | Role |
|--------|----------|------|
| PySceneDetect | Classical content-based detection | Classical baseline |
| TransNetV2 | Pretrained deep learning | Deep learning baseline |
| Proposed model | Custom spatiotemporal deep learning | Project contribution |

PySceneDetect and TransNetV2 are external methods used
exclusively as comparative baselines.

The proposed model has been implemented independently using
PyTorch. Full training is in progress on the established development split.

## Dataset

The project uses the ClipShots dataset.

Official repository:

https://github.com/Tangshitao/ClipShots

The initial dataset audit identified the following annotation
statistics:

| Official split | Videos | Annotated frames |
|----------------|-------:|-----------------:|
| Train | 3,657 | 23,523,366 |
| Only gradual | 1,760 | 5,907,246 |
| Test | 500 | 3,241,806 |
| Total | 5,917 | 32,672,418 |

These values describe the locally audited annotation files.

Physical integrity and full decoding have been verified for
all 5916 nonempty source videos. One zero-byte training
video is documented as unavailable.

A deterministic development split contains 3273 training
videos, 364 validation videos and 1752 supplemental candidates.

All 500 official test videos have been preserved.

The official test set will remain separate from model training,
hyperparameter selection and threshold calibration.

Dataset files are stored outside this repository.

## Experimental Evaluation

The planned evaluation includes:

- Precision, recall and F1-score.
- Hard cut and gradual transition analysis.
- Model parameter count.
- Computational complexity.
- Inference throughput and execution time.
- GPU memory consumption.
- Training and validation behavior.
- Architecture ablation studies, where computationally feasible.

A common evaluation protocol will be defined before the final
comparative experiments.

## Computing Environment

Development and experimentation are performed on an HPC cluster
using SLURM for resource allocation.

The initial hardware audit verified access to an NVIDIA Tesla
V100-SXM2 GPU with 32 GiB of VRAM.

A dedicated sbd-torch environment uses Python 3.10.22
and PyTorch 2.14.1+cu126.

Native CUDA execution and complete synthetic model forward
and backward passes have been verified on the V100.

GPU acceleration is used for model training and is planned for
neural network inference.

PySceneDetect will retain its standard CPU-based execution.

The software environments and hardware configurations used for
the experiments will be documented.

## Repository Structure

    .
    |-- baselines/       External method integrations
    |-- checkpoints/     Local model checkpoints
    |-- configs/         Experiment configurations
    |-- docs/            Technical documentation
    |-- environments/    Software environment definitions
    |-- experiments/     Experiment metadata
    |-- logs/            Runtime and SLURM logs
    |-- reports/         Scientific reports
    |-- results/         Experimental results
    |-- scripts/         Execution entry points
    |-- slurm/           HPC job scripts
    |-- src/             Custom model and supporting code
    `-- tests/           Automated tests

## Reproducibility

The project aims to preserve:

- Versioned source code and configurations.
- Software dependency specifications.
- Deterministic dataset manifests.
- Random seeds.
- Hardware and runtime metadata.
- Training and evaluation metrics.
- Documented experimental protocols.

Large datasets, generated artifacts and model checkpoints are
excluded from Git version control.

## Project Status

Phases 00-11 are completed, with documented reservations.
Phase 12 (Full Training) is in progress. Final comparative
evaluation and ablation studies remain pending.

The custom PyTorch model contains 183,474 trainable parameters
and a 126-frame raw receptive field. The initial implementation
passed synthetic and sampled real-video integration checks.

- Training pipeline: implemented; controlled optimizer-checkpoint resume passed.
- Smoke training: 10 epochs, 20 optimizer updates; fixed-batch memorization verified.
- Pilot training: two controlled three-epoch runs, 582 updates each.
- Selected positive weights: 14.19 for hard cuts and 7.52 for gradual transitions.
- Latest full regression: 160/160 tests passed.
- Full training: eight epochs, batch size 16, AdamW, initial learning rate 0.0003,
  complete primary training and validation inventories, one V100 allocation.
- Gradual-transition detection remains an open limitation.
- The official 500-video test set has not been used for training or model selection.

The first pilot obtained frame-level AP of 88.28% (hard cut) and
2.56% (gradual). These are small development-subset diagnostics,
not event-level or official-test performance.

Instructor approval remains pending. The project author explicitly
authorized this bounded full-training run (D091) without treating
instructor approval as received.

## Documentation

Project documentation will be maintained in the `docs/`
directory, including:

- [Project context](docs/PROJECT_CONTEXT.md).
- [Development roadmap](docs/ROADMAP.md).
- [Technical decisions](docs/DECISIONS.md).
- [Current project status](docs/STATUS.md).
- [Phase 00 report](docs/phases/00_cluster_resource_audit.md).
- [Phase 01 report](docs/phases/01_repository_initialization.md).
- [Phase 02 report](docs/phases/02_state_of_the_art.md).
- [Phase 03 report](docs/phases/03_dataset_acquisition.md).
- [Phase 04 report](docs/phases/04_dataset_analysis.md).
- [Phase 05 report](docs/phases/05_data_preprocessing.md).
- [Phase 06 report](docs/phases/06_architecture_design.md).
- [Phase 07 report](docs/phases/07_model_implementation.md).
- [Phase 08 report](docs/phases/08_model_testing.md).
- [Phase 09 report](docs/phases/09_training_pipeline.md).
- [Phase 10 report](docs/phases/10_smoke_training.md).
- [Phase 11 report](docs/phases/11_pilot_training.md).
- [Complete model GPU validation evidence](docs/evidence/phase07/model_gpu_validation_36586.json).
- [Model architecture](docs/MODEL_ARCHITECTURE.md).
- Dataset documentation (planned).
- Experimental protocol (planned).

## Author

**Vincenzo Bucciero**

Master's Degree in Machine Learning and Big Data

University of Naples Parthenope

Multimedia Course Project

## References

- ClipShots: https://github.com/Tangshitao/ClipShots
- PySceneDetect: https://github.com/Breakthrough/PySceneDetect
- TransNetV2: https://github.com/soCzech/TransNetV2

Additional scientific references and design motivation
are documented in the Phase 02 state-of-the-art report.
