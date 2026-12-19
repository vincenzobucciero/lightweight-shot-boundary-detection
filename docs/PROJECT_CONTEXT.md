# Project Context

## 1. Project Identity

| Field | Value |
|---|---|
| Project | Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection |
| Repository | lightweight-shot-boundary-detection |
| Author | Vincenzo Bucciero |
| University | University of Naples Parthenope |
| Degree | Machine Learning and Big Data |
| Course | Multimedia |
| Instructor | Prof. Francesco Camastra |
| Project initialization | December 19, 2026 |
| Documentation language | English |
| Primary programming language | Python |
| Primary deep learning framework | PyTorch |
| Project direction approval | Pending |

## 2. Background and Motivation

This project represents a new development effort following
the previous project:

Classical vs Deep Learning Approaches for Video Shot
Boundary Detection.

The previous project focused on the comparative evaluation
of two existing shot boundary detection methods:

- PySceneDetect.
- TransNetV2.

It included dataset inspection, benchmark construction,
ground-truth processing, evaluation algorithms, HPC execution
and comparative analysis.

However, its primary scientific contribution was comparative
rather than architectural.

Following instructor feedback, the new project shifts its
primary objective toward the independent design, implementation
and training of a custom deep learning model.

The previous benchmark remains useful as preliminary work,
but it is not the main contribution of the new project.

## 3. Scientific Objective

The primary objective is to investigate a lightweight
spatiotemporal neural architecture for detecting shot
boundaries in video sequences.

The proposed model should address:

- Abrupt shot transitions (hard cuts).
- Gradual shot transitions.
- Non-transition frames.
- Temporal dependencies between consecutive frames.
- Computational efficiency.

The project must demonstrate an independently implemented
and trained neural network.

The comparative evaluation is intended to characterize
the proposed model rather than replace its implementation
as the primary contribution.

## 4. Research Question

Can a lightweight spatiotemporal deep learning architecture
achieve a competitive trade-off between shot boundary
detection accuracy and computational efficiency?

The project does not assume that the proposed model will
outperform all existing methods.

Experimental conclusions must be supported by measured
results.

## 5. Relationship to Multimedia Course Topics

The project is connected to the following course concepts:

- Video information retrieval.
- Video indexing.
- Video segmentation.
- Physical shots and logical scenes.
- Hard cuts and gradual transitions.
- Frame discontinuity functions.
- Pixel-based shot boundary detection.
- Block-based shot boundary detection.
- Histogram-based shot boundary detection.
- Feature-based transition classification.
- Temporal relationships between video frames.
- Keyframe extraction as a downstream application.

The proposed neural architecture investigates learned spatial
and temporal representations instead of relying exclusively
on handcrafted discontinuity measures.

The literature review and final report should explicitly
connect the implemented approach to the relevant course
material.

Keyframe extraction and video retrieval are contextual
applications, not additional implementation objectives.

## 6. Proposed Technical Direction

The initial architectural candidate consists of:

1. Video decoding and frame preprocessing.
2. Spatial feature extraction using a lightweight CNN.
3. Temporal feature modeling using temporal convolutions.
4. Frame-level transition classification.
5. Temporal postprocessing.
6. Shot boundary generation.

The initial prediction formulation considers three classes:

- Class 0: No transition.
- Class 1: Hard cut.
- Class 2: Gradual transition.

The architecture is provisional.

The following elements have not yet been finalized:

- Input resolution.
- Sequence length.
- Temporal receptive field.
- CNN depth and channel dimensions.
- Temporal convolution configuration.
- Classification head.
- Loss function.
- Sampling strategy.
- Optimizer and learning rate.
- Batch size.
- Training duration.
- Postprocessing rules.

The final architecture will be selected after literature
review, dataset analysis and controlled development
experiments.

The initial training direction is to train the proposed
model from randomly initialized parameters.

Any later use of pretrained components must be explicitly
documented and justified.

## 7. Comparative Baselines

### 7.1 PySceneDetect

Classical content-based shot boundary detection.

Role:

- Classical reference method.
- Comparison against handcrafted feature-based detection.
- CPU-based execution.

### 7.2 TransNetV2

Pretrained deep learning shot boundary detection.

Role:

- Established neural reference method.
- Comparison against a pretrained architecture.
- GPU-based inference, subject to runtime validation.

### 7.3 Proposed Model

Independently designed and implemented spatiotemporal
neural architecture.

Role:

- Primary project contribution.
- Training using ClipShots development data.
- GPU-based training and inference.
- Accuracy and computational efficiency evaluation.

External baseline architectures must not be presented
as original project contributions.

## 8. Previous Project Preservation

Previous repository:

    /home/v.bucciero/projects/shot-boundary-detection

Recorded branch:

    master

Recorded checkpoint:

    94c8715ce34d022482e9e1f4ffc0dbf2e96dda90

Checkpoint message:

    Ignore temporary report archives and backups

The previous repository must remain independent from
the new project.

Existing source code may be selectively reused for
supporting functionality, including:

- Dataset annotation parsing.
- Dataset archive inspection.
- Video extraction.
- Ground-truth generation.
- Evaluation metrics.
- One-to-one transition matching.
- Baseline integration.
- SLURM execution scripts.

Reused components must be reviewed, adapted and documented.

Existing benchmark results are preliminary evidence only.

They must not be mixed with the new final experimental
results without explicitly documenting the different
datasets, hardware and evaluation protocols.

## 9. Dataset

The project uses ClipShots.

Official repository:

https://github.com/Tangshitao/ClipShots

Recorded annotation repository checkpoint:

    8d033e2591c23b00806179676e0a0b7461468281

### 9.1 Official Dataset Statistics

| Statistic | Train | Only gradual | Test | Total |
|---|---:|---:|---:|---:|
| Videos | 3657 | 1760 | 500 | 5917 |
| Annotated frames | 23523366 | 5907246 | 3241806 | 32672418 |
| Hard cuts | 117456 | 4540 | 4903 | 126899 |
| Gradual transitions | 31374 | 5839 | 2301 | 39514 |
| Positive-length transitions | 148830 | 10379 | 7204 | 166413 |
| Malformed intervals | 98 | 6 | 5 | 109 |
| Potential out-of-bounds intervals | 0 | 5 | 0 | 5 |
| Empty annotations | 1351 | 758 | 158 | 2267 |

These statistics describe the annotation files.

They do not yet establish complete physical video
availability or annotation correctness.

### 9.2 Dataset Availability

The three original archive parts are already present
on the HPC cluster:

    /home/v.bucciero/projects/shot-boundary-detection/data/raw/clipshots/

Files:

- ClipShots-a
- ClipShots-b
- ClipShots-c

Combined size:

    48,303,763,769 bytes

Approximately 44.99 GiB.

A historical GZIP integrity verification completed
successfully on November 10, 2026.

Current archive integrity and complete video coverage
must be verified during dataset preparation.

### 9.3 Dataset Split Policy

The official test set contains 500 annotated videos.

The target is to evaluate all available official test
videos under a predefined and documented protocol.

ClipShots does not provide a dedicated validation split.

A validation set will be constructed exclusively from
official development data.

The split must be performed at video level.

The following restrictions apply:

- No test videos in model training.
- No test videos in validation.
- No test-based hyperparameter selection.
- No test-based threshold calibration.
- No undocumented exclusion of difficult test videos.
- No silent modification of original annotations.

No overlapping filenames were identified between the
three official annotation splits.

This does not establish the absence of duplicate
video content under different filenames.

The official JSON annotations and TXT video lists
have been verified to contain identical filename sets.

### 9.4 Only Gradual Split

The only_gradual split contains both hard cut and
gradual transition annotations.

Its annotation completeness and intended supervision
must be investigated before using it for training.

Unannotated frames must not automatically be treated
as reliable negative examples until the annotation
semantics have been established.

### 9.5 Annotation Anomalies

Malformed and potentially out-of-bounds intervals
were identified during the initial audit.

Original annotations must remain unchanged.

Any filtering, correction, masking or derived label
generation must be documented and reproducible.

### 9.6 Dataset Storage

Proposed dataset root:

    /home/v.bucciero/datasets/clipshots/

The dataset will be stored outside the Git repository.

Original videos, extracted frames and large binary
artifacts must not be committed to Git.

Dataset extraction must not begin before storage
requirements and permitted usage have been assessed.

## 10. Computing Environment

### 10.1 Development Environment

- VS Code Remote SSH.
- Integrated Bash terminal.
- Rocky Linux 8.10.
- Git.
- Micromamba.
- SLURM.

Login node:

    fesrv.e4.cluster

New repository:

    /home/v.bucciero/projects/lightweight-shot-boundary-detection

The normal working directory is the new repository root.

### 10.2 Verified GPU Environment

| Component | Recorded value |
|---|---|
| GPU | NVIDIA Tesla V100-SXM2-32GB |
| VRAM | 32768 MiB |
| Compute capability | 7.0 |
| NVIDIA driver | 570.86.10 |
| CUDA toolkit | 12.8 |
| Verified node | gn03 |
| Verification job | 36052 |
| SLURM version | 23.11.3 |

The V100 is the initial reference GPU for development.

A partition named h100gpu is available, but its actual
GPU configuration has not yet been verified.

The project must not depend on H100 availability.

### 10.3 HPC Execution Policy

- Heavy workloads must run through SLURM.
- The login node is reserved for lightweight operations.
- GPU resources must be allocated only when required.
- CPU preprocessing should use appropriate CPU nodes.
- GPU training must support checkpointing and resumption.
- Resource requests should reflect measured requirements.
- Long-running jobs must record execution metadata.

SLURM accounting storage is disabled.

Independent experiment logging is therefore required.

### 10.4 Storage Constraints

The shared home filesystem had approximately 58 TiB
available during the initial audit.

This is shared filesystem capacity, not a confirmed
personal storage allowance.

Personal quota remains undetermined.

The preprocessing strategy must account for storage
consumption and shared filesystem performance.

## 11. Software Environment Strategy

Micromamba is the selected environment manager.

The proposed environment separation is:

- sbd-lightweight: custom PyTorch model and supporting tools.
- sbd-lightweight-transnet: TensorFlow-based TransNetV2.

Existing environments from the previous project must
remain unchanged.

Python 3.11 is an initial candidate for the new
PyTorch environment.

Exact framework and dependency versions have not yet
been selected.

PyTorch compatibility with the V100 must be verified
through actual GPU execution.

TensorFlow GPU compatibility must also be verified.

Environment definitions and resolved dependency
information must be preserved for reproducibility.

## 12. Experimental Principles

The experimental protocol must be defined before
final comparative evaluation.

Planned measurements include:

- Precision.
- Recall.
- F1-score.
- Hard cut detection performance.
- Gradual transition detection performance.
- Model parameter count.
- Computational complexity.
- Inference throughput.
- End-to-end execution time.
- GPU memory consumption.
- Training and validation behavior.

Neural inference comparisons should use equivalent
hardware and clearly defined timing boundaries.

PySceneDetect retains its standard CPU-based execution.

CPU and GPU runtime comparisons must explicitly
document their different hardware configurations.

Architecture ablations and multiple random seeds
should be considered where computationally feasible.

## 13. Reproducibility Requirements

Each significant experiment should record:

- Git commit.
- Experiment identifier.
- Dataset manifest.
- Model configuration.
- Training configuration.
- Evaluation configuration.
- Random seed.
- Software environment.
- GPU and CPU information.
- SLURM job identifier.
- Training duration.
- Validation metrics.
- Checkpoint information.
- Final evaluation results.
- Execution status.

Reported results must be traceable to their
corresponding configurations and source code.

Failed or incomplete experiments must not be
presented as successful runs.

## 14. Development Workflow

Development follows numbered phases and steps.

Each phase should have:

1. A clearly defined objective.
2. Explicit implementation activities.
3. Incremental validation.
4. Documented results.
5. Recorded technical decisions.
6. Known limitations.
7. A completion report.

Commands are executed by the project author through
VS Code Remote SSH.

Command outputs are reviewed before proceeding to
dependent activities.

Significant validated milestones should be preserved
through Git commits.

Each completed phase must have a dedicated Markdown
report in:

    docs/phases/

Documentation must distinguish:

- Verified observations.
- Confirmed decisions.
- Proposed decisions.
- Pending activities.
- Experimental hypotheses.
- Measured results.

Avoid unnecessary administrative overhead that does
not support implementation or reproducibility.

## 15. Project Scope

### Primary contribution

- Design of a custom neural architecture.
- Independent implementation.
- Model training.
- Experimental evaluation.
- Comparison against established baselines.
- Computational efficiency analysis.

### Secondary objectives

- Architecture ablation studies.
- Multiple-seed evaluation.
- Detailed error analysis.
- Reproducible inference demonstration.

### Outside the current scope

- Development of a graphical application.
- Full video retrieval system.
- Semantic video understanding.
- Video summarization system.
- Independent keyframe extraction system.
- Production deployment.
- Distributed multi-GPU training unless justified.

The project should prioritize completing and validating
one meaningful original implementation.

## 16. Current Limitations

The following issues remain open:

- Instructor approval of the revised project direction.
- Complete physical dataset coverage.
- Current archive integrity verification.
- Personal storage allowance.
- Only gradual annotation semantics.
- Final annotation anomaly policy.
- PyTorch GPU runtime compatibility.
- TensorFlow GPU runtime compatibility.
- H100 hardware verification.
- Final model architecture.
- Final experimental protocol.
- New repository license.

These limitations must not be silently treated as
resolved.

## 17. Documentation Entry Points

- README.md: public project overview.
- docs/PROJECT_CONTEXT.md: project context and constraints.
- docs/ROADMAP.md: development phases and milestones.
- docs/DECISIONS.md: technical decision history.
- docs/STATUS.md: current project state.
- docs/ARCHITECTURE.md: model design (planned).
- docs/DATASET.md: dataset preparation and analysis (planned).
- docs/EXPERIMENTAL_PROTOCOL.md: evaluation methodology (planned).
- docs/phases/: individual phase completion reports.
- docs/phases/00_cluster_resource_audit.md: completed resource audit.
- docs/phases/01_repository_initialization.md: repository initialization report.

The current operational state should be maintained
in STATUS.md rather than repeatedly rewriting the
entire project context.
