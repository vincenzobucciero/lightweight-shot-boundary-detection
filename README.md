# Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection

**Architecture Design, Training and Comparative Evaluation**

![Status](https://img.shields.io/badge/Status-Completed%20with%20reservations-green)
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
Eight full epochs and validation-only event calibration have completed.
The common official-test comparative benchmark, repeated development efficiency analysis and post-hoc error analysis are complete with reservations.

See [Model architecture](docs/MODEL_ARCHITECTURE.md).

## Comparative Evaluation

The proposed architecture was evaluated against two
established shot boundary detection approaches.

| Method | Approach | Role |
|--------|----------|------|
| PySceneDetect | Classical content-based detection | Classical baseline |
| TransNetV2 | Pretrained deep learning | Deep learning baseline |
| Proposed model | Custom spatiotemporal deep learning | Project contribution |

PySceneDetect and TransNetV2 are external methods used
exclusively as comparative baselines.

The proposed model has been implemented independently using
PyTorch. Full training has completed on the established development split.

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

The experimental evaluation includes:

- Precision, recall and F1-score.
- Hard cut and gradual transition analysis.
- Model parameter count.
- Computational complexity.
- Inference throughput and execution time.
- GPU memory consumption.
- Training and validation behavior.
- Architecture ablation studies, where computationally feasible.

The common evaluation protocol was frozen on development data
before the official test benchmark. See [benchmark configuration](configs/evaluation/common_benchmark_v1.json).

## Computing Environment

Development and experimentation are performed on an HPC cluster
using SLURM for resource allocation.

The initial hardware audit verified access to an NVIDIA Tesla
V100-SXM2 GPU with 32 GiB of VRAM.

A dedicated sbd-torch environment uses Python 3.10.22
and PyTorch 2.14.1+cu126.

Native CUDA execution and complete synthetic model forward
and backward passes have been verified on the V100.

GPU acceleration was used for model training and neural inference.

PySceneDetect retains its CPU-based execution.

The software environments and hardware configurations are documented
in the phase reports and [reproducibility guide](docs/REPRODUCIBILITY.md).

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

Large datasets, runtime artifacts and model checkpoints are
excluded from Git version control. The frozen technical report and
its explicitly identified source figures, presentation and speaker guides are intentional exceptions.

## Project Status

Phases 00-12 are completed, with documented reservations.
Phase 13 additional ablations are deferred. Phases 14-19 are completed with reservations. The project deliverables are ready for discussion; the actual examination and timed rehearsal are not attested.

The custom 183474-parameter PyTorch model completed eight full
primary-development epochs from scratch on one V100: 81360
optimizer updates. All 170 regression tests and 1620 event
reference-equivalence cases passed. The best of epochs 6 and 8
after 600 validation-only calibration combinations is epoch 8.

| Validation event metric | Selected epoch 8 |
|---|---:|
| Hard-cut F1 | 85.77% |
| Gradual-transition F1 | 58.77% |
| Macro F1 | 72.27% |
| Typed micro F1 | 81.13% |
| Type-agnostic micro F1 | 83.20% |

Hard threshold 0.9, gradual threshold 0.7, merge gap 2.
See [trained candidate](configs/model/lightweight_sbd_trained_v1.json)
and [Phase 12 report](docs/phases/12_full_training.md).
Validation selection is not unbiased test performance.
Gradual detection remains an open limitation. The author confirmed the instructor prerequisite and authorized the completed official benchmark.

### Common validation comparison

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 | 75.78% | 0.00% | 37.89% | 68.78% | 73.72% |
| B02 | 82.42% | 56.98% | 69.70% | 78.57% | 82.69% |
| M01 | 85.77% | 58.77% | 72.27% | 81.13% | 83.20% |

Validation-selected settings are frozen; these are not held-out test results. TransNetV2 at default threshold 0.5 achieves 84.33% agnostic F1.

### Official test comparison

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 PySceneDetect | 66.09% | 0.00% | 33.05% | 55.21% | 61.55% |
| B02 TransNetV2 | 68.79% | 63.40% | 66.10% | 67.37% | 72.18% |
| M01 Lightweight SBD | 79.66% | 61.70% | 70.68% | 73.73% | 75.28% |

500/500 official videos; fixed validation-selected settings; common project event evaluator. M01 leads hard, macro and both micro F1; B02 leads gradual F1. Phase 14 operational timing is preliminary; repeated Phase 15 development timing follows.

### Computational efficiency

| Method | Device | Trainable parameters | Median FPS | Min-Max FPS | Typed test F1 |
|---|---|---:|---:|---:|---:|
| B01 PySceneDetect | CPU | 0 | 1,456.11 | 1,453.74-1,457.42 | 55.21% |
| B02 TransNetV2 | V100 | 7,616,258 | 1,846.33 | 1,841.83-1,846.64 | 67.37% |
| M01 Lightweight SBD | V100 | 183,474 | 2,784.97 | 2,776.34-2,787.98 | 73.73% |

Timing uses 12 validation videos, three repetitions; F1 is from the separate official test. CPU B01 and V100 neural deployments differ. M01 has fewer trainable parameters and higher observed throughput, but its operational GPU allocator peak is larger than B02's.

- [Phase 15 report](docs/phases/15_computational_efficiency_analysis.md).
- [Efficiency figure](docs/evidence/phase15/efficiency_comparison.png).
- [Accuracy-throughput figure](docs/evidence/phase15/accuracy_efficiency.png).

### Error analysis

M01 reduces hard-cut false positives by 60.7% relative to B02 and detects 65.72% of 2-5-frame gradual references versus 31.44% for B02; gradual false positives remain a limitation. Six preselected AI-assisted visual reviews illustrate plausible, not causal, failure modes. No test tuning.

- [Phase 16 report](docs/phases/16_error_analysis.md).
- [Gradual duration recall](docs/evidence/phase16/gradual_duration_recall.png).

### Reproducibility and final validation

The original archived metrics were reproduced, 195 unit tests and 1,620 reference equivalence cases passed, and the fixed validation-video replay had zero probability error. The environment and external artifact limitations are documented.

- [Reproducibility guide](docs/REPRODUCIBILITY.md).
- [Phase 17 report](docs/phases/17_reproducibility_and_final_validation.md).

### Technical report

The English scientific report was reviewed and accepted by the project
author on 2026-12-26. It preserves the frozen experimental results and
explicitly distinguishes measured evidence from limitations.

- [Technical report (PDF)](reports/technical_report/lightweight_sbd_technical_report.pdf).
- [Editable LaTeX source](reports/technical_report/main.tex).
- [Build instructions](reports/technical_report/README.md).
- [Phase 18 report](docs/phases/18_technical_report.md).

### Presentation and separate demonstration

The 14-slide presentation is archived with Italian speaker notes (14:10
estimated, excluding the separate demonstration), the offline demo guide
and technical-question preparation. The demo media remain outside Git.
No new training, official test inference or calibration was performed.

- [Presentation (PPTX)](reports/presentation/lightweight_sbd_presentation.pptx).
- [Speaker notes](reports/presentation/speaker_notes.md).
- [Demonstration and preparation guide](reports/presentation/README.md).
- [Phase 19 report](docs/phases/19_presentation_and_demonstration.md).

## Documentation

Project documentation is maintained in the `docs/`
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
- [Phase 12 report](docs/phases/12_full_training.md).
- [Phase 13 deferral](docs/phases/13_ablation_studies.md).
- [Phase 14 report](docs/phases/14_full_comparative_benchmark.md).
- [Complete model GPU validation evidence](docs/evidence/phase07/model_gpu_validation_36586.json).
- [Model architecture](docs/MODEL_ARCHITECTURE.md).
- [Dataset pipeline](configs/dataset/clipshots_pipeline_v1.json).
- [Frozen experimental protocol](configs/evaluation/common_benchmark_v1.json).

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
