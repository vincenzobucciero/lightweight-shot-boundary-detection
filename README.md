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
and gradual-transition logits. Training will use masked
binary cross-entropy with logits.

The initial architecture has been implemented in PyTorch.
The actual trainable parameter count matches the analytical design.

Synthetic CPU and CUDA tests verified forward and backward
execution, masked loss, virtual-frame isolation and numerical
equivalence between full-sequence and stitched-window logits.

Real-video development integration and checkpoint restoration
have passed. Training and experimental evaluation remain pending.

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
PyTorch and will be trained on the established development split.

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

GPU acceleration is planned for model training and neural
network inference.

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

The project has completed Phases 00-08, with the
documented reservations recorded in STATUS.md.

The dataset and preprocessing pipeline are implemented
and validated at the data level.

The initial custom model has been implemented in PyTorch.
The verified architecture contains 183,474 trainable
parameters and a 126-frame raw receptive field.

The complete model passed synthetic CPU and CUDA
forward and backward validation.

Eight full-sequence versus stitched-window GPU checks
passed, with a maximum reported absolute error of 1.907e-06.

The full repository unit-test regression passed 148/148 tests.

- HPC resource audit: completed with reservations.
- Repository initialization: completed.
- Literature review: completed.
- Dataset acquisition and analysis: completed with reservations.
- Data preprocessing: completed with reservations.
- Architecture design: completed with reservations.
- Model implementation: completed with reservations.
- Model testing: completed with reservations.
- Model training and comparative evaluation: pending.

The next planned phase is Phase 09 - Training Pipeline.

Real ClipShots development batches passed GPU integration,
temporal reconstruction and model checkpoint restoration.

The custom model has not yet been trained.
No detector accuracy or final comparative evaluation results
are available.

Instructor approval remains pending. The project author
explicitly authorized Phase 07 implementation and smoke
testing without authorizing full training or treating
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
