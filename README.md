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

The initial architectural direction combines spatial feature
extraction with temporal sequence modeling.

    Video
      |
      v
    Frame Preprocessing
      |
      v
    Spatial Feature Extraction (CNN)
      |
      v
    Temporal Feature Modeling (TCN)
      |
      v
    Frame-level Transition Predictions
      |
      v
    Temporal Postprocessing
      |
      v
    Shot Boundaries

The architecture is currently a design proposal.

Its final configuration will be determined through literature
review, dataset analysis, implementation and validation
experiments.

The initial prediction formulation considers three classes:

| Class | Description |
|-------|-------------|
| 0 | No transition |
| 1 | Hard cut |
| 2 | Gradual transition |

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

The proposed model will be implemented and trained independently
using PyTorch.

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

These values describe the official annotation files.

Physical video availability, decoding integrity and annotation
consistency will be validated before training.

A validation set will be constructed exclusively from the
official development data.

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

The project has completed Phases 00-05, including the cluster audit,
repository initialization, state-of-the-art study, dataset acquisition,
dataset analysis and preprocessing.

The current data pipeline includes display-aware RGB preprocessing,
frame-level targets and supervision masks, deterministic temporal
window selection, bounded sequential decoding, a multi-video iterable
dataset and contiguous batch collation.

The initial preprocessing candidate uses 64 x 36 RGB input frames,
256-position temporal windows and 131-frame nonoverlapping cores.

The full repository unit-test regression passed 148/148 tests,
including 127 tests introduced during Phase 05.

The next planned phase is Phase 06 - Architecture Design.
The custom neural model has not yet been implemented or trained.

- HPC resource audit: completed with documented reservations.
- Repository initialization: completed.
- Literature review: planned.
- Dataset preparation: planned.
- Architecture design: planned.
- Model implementation: planned.
- Training and evaluation: planned.

No custom model training or final comparative evaluation has
been performed in this repository.

The proposed project direction is awaiting instructor approval.
The project author authorized the scoped dataset preparation and
preprocessing activities. This does not constitute instructor approval
of the revised project.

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
- Architecture documentation (planned).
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

Additional scientific references will be included following
the literature review.
