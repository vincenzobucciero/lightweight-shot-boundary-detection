# Project Roadmap

## 1. Purpose

This document defines the development roadmap for the
Lightweight Spatiotemporal Deep Learning for Video Shot
Boundary Detection project.

The primary contribution is the independent design,
implementation and training of a custom neural network.

Comparative evaluation supports the characterization
of the proposed architecture.

The roadmap is progressive and may be refined according
to instructor feedback, experimental evidence and
computational constraints.

## 2. Status Definitions

| Status | Meaning |
|---|---|
| PENDING | Activity not started |
| IN PROGRESS | Activity currently being performed |
| COMPLETED | Activity completed and validated |
| COMPLETED WITH RESERVATIONS | Completed with documented limitations |
| BLOCKED | Activity cannot proceed |
| DEFERRED | Activity intentionally postponed |

## 3. Priority Levels

| Priority | Meaning |
|---|---|
| P0 | Essential project contribution |
| P1 | Main experimental objectives |
| P2 | Additional scientific analysis |
| P3 | Optional extensions |

P0 activities take precedence over optional optimization
and additional experimental complexity.

## 4. Phase Overview

| Phase | Activity | Priority | Status |
|---|---|---|---|
| 00 | Cluster Resource Audit | P0 | COMPLETED WITH RESERVATIONS |
| 01 | Repository Initialization | P0 | COMPLETED |
| 02 | State of the Art | P0 | COMPLETED |
| 03 | Dataset Acquisition | P0 | COMPLETED WITH RESERVATIONS |
| 04 | Dataset Analysis | P0 | COMPLETED WITH RESERVATIONS |
| 05 | Data Preprocessing | P0 | COMPLETED WITH RESERVATIONS |
| 06 | Architecture Design | P0 | COMPLETED WITH RESERVATIONS |
| 07 | Model Implementation | P0 | COMPLETED WITH RESERVATIONS |
| 08 | Model Testing | P0 | COMPLETED WITH RESERVATIONS |
| 09 | Training Pipeline | P0 | COMPLETED WITH RESERVATIONS |
| 10 | Smoke Training | P0 | COMPLETED WITH RESERVATIONS |
| 11 | Pilot Training | P0 | COMPLETED WITH RESERVATIONS |
| 12 | Full Training | P0 | COMPLETED WITH RESERVATIONS |
| 13 | Ablation Studies | P2 | DEFERRED |
| 14 | Full Comparative Benchmark | P1 | COMPLETED WITH RESERVATIONS |
| 15 | Computational Efficiency Analysis | P1 | COMPLETED WITH RESERVATIONS |
| 16 | Error Analysis | P2 | COMPLETED WITH RESERVATIONS |
| 17 | Reproducibility and Final Validation | P0 | COMPLETED WITH RESERVATIONS |
| 18 | Technical Report | P0 | COMPLETED WITH RESERVATIONS |
| 19 | Presentation and Demonstration | P0 | COMPLETED WITH RESERVATIONS |

## 5. Detailed Development Phases

### Phase 00 - Cluster Resource Audit

Objective:

Assess the feasibility of the proposed project using
the available HPC infrastructure.

Activities:

- Inspect the development environment.
- Identify CPU, RAM and GPU resources.
- Inspect SLURM configuration.
- Verify GPU access.
- Assess storage availability.
- Inspect existing software environments.
- Inspect the previous project repository.
- Assess ClipShots dataset availability.
- Document technical limitations.

Deliverable:

    docs/phases/00_cluster_resource_audit.md

Completion criteria:

- Available resources documented.
- Initial GPU access verified.
- Dataset availability assessed.
- Remaining limitations explicitly recorded.

Status: COMPLETED WITH RESERVATIONS.

### Phase 01 - Repository Initialization

Objective:

Establish an independent and reproducible development
repository.

Activities:

- Initialize the Git repository.
- Create the project directory structure.
- Configure Git exclusion rules.
- Create the project README.
- Document project context.
- Define the development roadmap.
- Establish decision and status documents.
- Import the Phase 00 completion report.
- Validate the repository structure.
- Create the initial Git checkpoint.
- Document phase completion.

Deliverable:

    docs/phases/01_repository_initialization.md

Completion criteria:

- Repository structure validated.
- Initial documentation available.
- Previous repository preservation verified.
- Initial Git checkpoint created.

Status: COMPLETED.

### Phase 02 - State of the Art

Objective:

Establish the scientific foundations of the proposed
architecture.

Activities:

- Review relevant Multimedia course material.
- Review classical shot boundary detection methods.
- Study the ClipShots dataset publication.
- Study TransNetV2.
- Review lightweight spatial feature extraction.
- Review temporal convolutional architectures.
- Investigate existing CNN-based shot detection models.
- Identify suitable design choices.
- Establish the scientific positioning of the project.

Deliverables:

- Literature review.
- Scientific references.
- Architectural design rationale.
- Phase completion report.

Completion criteria:

- Relevant methods understood.
- Proposed approach scientifically motivated.
- Original implementation scope clearly defined.

**Status:** COMPLETED.

Completion date: 2026-12-19.

Completion report: [02_state_of_the_art.md](phases/02_state_of_the_art.md).

The literature review and preliminary architectural study are complete. The final architecture and experimental protocol remain subject to subsequent design and validation phases.

### Phase 03 - Dataset Acquisition

Objective:

Prepare and verify the complete ClipShots dataset.

Activities:

- Assess permitted storage usage.
- Verify existing archive integrity.
- Inspect complete archive membership.
- Compare archive contents with official annotations.
- Implement or adapt safe extraction procedures.
- Extract available official videos.
- Preserve original annotations.
- Generate physical dataset manifests.
- Validate video availability and decoding.

Deliverables:

- Verified dataset inventory.
- Dataset preparation scripts.
- Extraction and validation records.
- Phase completion report.

Completion criteria:

- Dataset coverage measured.
- Missing or invalid videos documented.
- Physical dataset available for subsequent analysis.

**Status:** COMPLETED WITH RESERVATIONS.

Completion date: 2026-12-20.

Completion report: [03_dataset_acquisition.md](phases/03_dataset_acquisition.md).

The consolidated dataset contains 5917 annotation records and 5916 physically verified and fully decodable videos, including all 500 test videos. One zero-byte source video is explicitly recorded as unavailable.

### Phase 04 - Dataset Analysis

Objective:

Understand the statistical and temporal properties
of the dataset.

Activities:

- Analyze transition distributions.
- Analyze video lengths and frame counts.
- Investigate class imbalance.
- Investigate annotation anomalies.
- Establish frame indexing conventions.
- Investigate only_gradual annotation semantics.
- Assess potential duplicate content.
- Define annotation handling policies.
- Construct a deterministic video-level validation split.
- Preserve the official test split.

Deliverables:

- Dataset analysis statistics.
- Dataset manifests.
- Annotation processing policy.
- Training and validation split definitions.
- Dataset documentation.

Completion criteria:

- Dataset supervision semantics understood sufficiently
  for the selected training strategy.
- Training and validation manifests finalized.
- Test data isolated from model development.

Implementation outcome:

- Status: COMPLETED WITH RESERVATIONS.
- All available video frame counts matched the annotations.
- 166408 valid events and 114 invalid intervals identified.
- 19 exact duplicate-content groups identified; eight had conflicting annotations.
- Deterministic development split: 3273 training and 364 validation videos.
- 1752 supplemental candidates retained under a separate partial-supervision policy.
- Official test inventory preserved: 500 videos.
- Exact content isolation verified; visual near-duplicate leakage remains unverified.
- Annotation target construction and mask implementation are deferred to preprocessing.
- Descriptive test statistics are not used for model or threshold selection.
- See [Phase 04 report](phases/04_dataset_analysis.md).

### Phase 05 - Data Preprocessing

Objective:

Develop an efficient and reproducible video preprocessing
and sampling pipeline.

Activities:

- Evaluate candidate frame resolutions.
- Investigate video decoding performance.
- Define frame normalization.
- Define temporal sequence sampling.
- Generate frame-level labels.
- Handle ambiguous or invalid annotations.
- Investigate class-balanced sampling.
- Compare decoding and caching strategies.
- Measure storage and throughput requirements.

Deliverables:

- Preprocessing implementation.
- Dataset configuration.
- Sampling and labeling documentation.
- Preprocessing performance measurements.

Completion criteria:

- Video sequences can be generated reproducibly.
- Labels are aligned with the selected frame convention.
- Storage and computational requirements are acceptable.

Implementation outcome:

- Status: COMPLETED WITH RESERVATIONS.
- Initial spatial candidate: display-aware 64 x 36 RGB letterboxing.
- All 5889 active video metadata records inspected for rotation compatibility.
- Effective supervision audited for all 5389 development videos.
- Separate hard-cut and gradual-transition targets and masks implemented.
- 256-position input windows with 63/131/62 left/core/right partitioning.
- Complete temporal index: 226462 windows.
- Eligible membership: 162717 training, 18049 validation and 7358 supplemental windows.
- Exhaustive and deterministic stratified subset sampling implemented.
- FFmpeg sequential decoding and bounded frame reuse implemented.
- Real pipeline validation: five videos, 17994 frames and 140 windows.
- CPU preprocessing pilot: nine training videos and 30966 frames per run.
- Streaming selected for its memory advantage and equivalent output content.
- Multi-video dataset and uint8 BTCHW batch collation implemented.
- Real dataset integration: six videos, 55 windows and 15 batches.
- Full regression: 148/148 unit tests passed.
- Configuration and evidence checksums consolidated.
- Persistent Slurm validation wrapper created and syntax-checked.
- Model receptive-field equivalence, masked loss, GPU integration,
  batch scheduling and final architecture remain pending.
- No detector training, test predictions or model comparison performed.
- See [Phase 05 report](phases/05_data_preprocessing.md).

### Phase 06 - Architecture Design

Objective:

Define the custom lightweight spatiotemporal model.

Activities:

- Select spatial feature extraction architecture.
- Define temporal modeling architecture.
- Determine input and output representations.
- Define temporal receptive field.
- Select candidate classification formulation.
- Define training loss.
- Define transition postprocessing.
- Estimate model size and computational complexity.

Initial architectural candidate:

    Lightweight CNN + Temporal Convolutional Network

Deliverables:

- Architecture specification.
- Model diagrams.
- Model configuration.
- Design rationale.

Completion criteria:

- Architecture is sufficiently specified for implementation.
- Design decisions are justified.
- Computational requirements are compatible with
  available hardware.

Design outcome:

- Status: COMPLETED WITH RESERVATIONS.
- Shared lightweight spatial CNN with five inverted residual blocks.
- Independent 128-dimensional frame embeddings.
- Explicit absolute temporal differences and 64-dimensional fusion.
- Five noncausal residual TCN blocks with dilations 1, 2, 4, 8 and 16.
- Feature receptive field: 125 positions.
- Raw-frame receptive field: 126 frames.
- Preprocessing window compatibility: 63/131/62 left/core/right.
- Two independent classification logits and masked BCE-with-logits.
- Initial class weights derived from training supervision statistics.
- Eight synthetic temporal boundary equivalence checks passed.
- Intermediate masking requirement demonstrated by negative control.
- Nine synthetic postprocessing reference checks passed.
- Analytical trainable parameters: 183474.
- Analytical MAC per input window: 893943808.
- Consolidated versioned architecture configuration created.
- Architecture specification and diagram documented.
- Full regression: 148/148 existing unit tests passed.
- At Phase 06 closure, actual PyTorch implementation, gradients,
  full-model equivalence and GPU measurements remained pending.
  The initial implementation and synthetic checks were subsequently
  completed in Phase 07. Final experimental selection remains pending.
- See [Phase 06 report](phases/06_architecture_design.md).
- See [Model architecture](MODEL_ARCHITECTURE.md).

### Phase 07 - Model Implementation

Objective:

Implement the proposed neural architecture independently
using PyTorch.

Activities:

- Initialize the Python package.
- Implement spatial feature extraction.
- Implement temporal feature modeling.
- Implement the prediction head.
- Implement model configuration handling.
- Implement the forward pass.
- Implement model parameter inspection.
- Document tensor dimensions and interfaces.

Deliverables:

- Custom model source code.
- Model configuration files.
- Implementation documentation.

Completion criteria:

- Complete model implementation available.
- Forward pass executable.
- Output dimensions consistent with the specification.

Implementation outcome:

- Status: COMPLETED WITH RESERVATIONS.
- Dedicated sbd-torch environment created and validated.
- Python 3.10.22 and PyTorch 2.14.1+cu126.
- Editable Python package initialized.
- Shared spatial encoder, temporal fusion, residual TCN and
  independent classification head implemented.
- Actual trainable parameters: 183474.
- Raw-frame receptive field verified: 126 frames.
- Masked weighted BCE-with-logits implemented and validated.
- Synthetic CPU forward and backward integration passed.
- Checksum-verified fixed-v1 runtime configuration implemented.
- Complete V100 CUDA validation passed: SLURM job 36586.
- Full/chunked numerical equivalence passed for eight lengths.
- Maximum reported absolute error: 1.907e-06.
- Synthetic single-window backward peak allocated memory:
  approximately 407.38 MiB.
- Synthetic single-window peak reserved memory: 518 MiB.
- Full repository unit-test regression: 148/148 passed.
- Persistent GPU validation scripts and evidence preserved.
- Real-video model integration, training, checkpoint testing
  and final experimental validation remain pending.
- See [Phase 07 report](phases/07_model_implementation.md).
- See [GPU validation evidence](evidence/phase07/model_gpu_validation_36586.json).

### Phase 08 - Model Testing

Objective:

Validate the correctness of the implemented model
and its supporting data pipeline.

Activities:

- Verify PyTorch GPU runtime compatibility.
- Test dataset and label generation.
- Test input and output tensor dimensions.
- Test temporal alignment.
- Test forward and backward passes.
- Test gradient propagation.
- Test numerical stability.
- Test checkpoint serialization.
- Perform CPU and GPU integration checks.

Deliverables:

- Unit tests.
- Integration tests.
- GPU compatibility records.
- Validation results.

Completion criteria:

- Critical implementation tests pass.
- Model executes correctly on the reference GPU.
- No unresolved critical implementation defects.

Testing outcome:

- Status: COMPLETED WITH RESERVATIONS.
- OpenCV and PyTorch runtime integrated.
- Existing FFmpeg and FFprobe executables reused.
- Five real development videos and 17 windows verified.
- GPU forward and backward execution passed.
- Real-video full/chunked logit error: 0.0.
- Model checkpoint restoration error: 0.0.
- No optimizer updates or test-set evaluation performed.
- See [Phase 08 report](phases/08_model_testing.md).

### Phase 09 - Training Pipeline

Executed: see [Phase 09 report](phases/09_training_pipeline.md).

Objective:

Implement a reproducible model training pipeline.

Activities:

- Implement training and validation loops.
- Implement loss computation.
- Configure optimizer and learning rate scheduling.
- Implement checkpoint saving and resumption.
- Implement metric calculation.
- Implement experiment logging.
- Configure random seeds.
- Implement GPU resource monitoring.
- Create SLURM training scripts.
- Validate software environment specifications.

Deliverables:

- Training implementation.
- Training configurations.
- SLURM scripts.
- Experiment metadata format.

Completion criteria:

- End-to-end training pipeline executable.
- Training can be resumed from checkpoints.
- Experiment configurations and metrics are recorded.

### Phase 10 - Smoke Training

Executed: see [Phase 10 report](phases/10_smoke_training.md).

Objective:

Verify the complete training workflow using a small
development subset.

Activities:

- Execute short GPU training runs.
- Validate data loading.
- Validate loss computation.
- Verify parameter updates.
- Perform small-subset overfitting checks.
- Verify checkpoint creation and resumption.
- Inspect GPU memory consumption.
- Identify critical runtime errors.

Deliverables:

- Smoke training logs.
- Validation results.
- Initial resource measurements.

Completion criteria:

- End-to-end training completes successfully.
- Learning behavior is consistent with the sanity checks.
- No unresolved critical runtime errors.

### Phase 11 - Pilot Training

Executed: see [Phase 11 report](phases/11_pilot_training.md).

Objective:

Establish a practical training configuration before
committing resources to full training.

Activities:

- Train on representative development subsets.
- Measure training throughput.
- Assess GPU memory requirements.
- Investigate batch size and sequence length.
- Investigate learning rate and loss configuration.
- Assess class imbalance handling.
- Evaluate validation performance.
- Estimate full training duration.

Deliverables:

- Pilot experiment configurations.
- Training and validation metrics.
- Resource consumption estimates.
- Selected full training configuration.

Completion criteria:

- Training configuration justified by measured evidence.
- Full training resource requirements estimated.
- No official test data used for model selection.

### Phase 12 - Full Training

Completed with reservations: eight epochs and validation-only event selection; see [Phase 12 report](phases/12_full_training.md).

Objective:

Train the proposed model using the validated official
development data and the selected sampling strategy.

Activities:

- Execute full training through SLURM.
- Monitor training and validation metrics.
- Preserve model checkpoints.
- Record runtime and hardware metadata.
- Resume interrupted jobs when necessary.
- Select the final checkpoint using validation data.
- Finalize model configuration and inference settings.

Deliverables:

- Trained model checkpoint.
- Training and validation curves.
- Final model configuration.
- Experiment metadata.

Completion criteria:

- A complete training run is available.
- Final checkpoint selected using validation criteria.
- Training results are reproducible and documented.

### Phase 13 - Ablation Studies

Deferred: additional experiments postponed; Phase 11 pilot evidence retained.

Objective:

Investigate the contribution of selected architectural
and training components.

Candidate comparisons:

- Spatial-only model.
- Spatial and temporal model.
- Alternative class imbalance handling.

Activities:

- Define controlled ablation experiments.
- Preserve comparable training conditions.
- Evaluate variants using validation data.
- Assess accuracy and computational trade-offs.
- Consider multiple random seeds when feasible.

Deliverables:

- Ablation configurations.
- Comparative metrics.
- Scientific interpretation.

Completion criteria:

- Completed comparisons are documented.
- Deferred experiments are explicitly identified.

This phase may be reduced or deferred if computational
constraints threaten the primary project objectives.

### Phase 14 - Full Comparative Benchmark

Completed with reservations: all 500 official test videos evaluated using frozen settings; see [Phase 14 report](phases/14_full_comparative_benchmark.md).

Objective:

Evaluate the proposed model against established
shot boundary detection approaches.

Methods:

- B01: PySceneDetect.
- B02: TransNetV2.
- M01: Proposed model.

Activities:

- Review and adapt existing baseline integrations.
- Verify TensorFlow GPU compatibility.
- Finalize the common evaluation protocol.
- Freeze model and baseline configurations.
- Validate transition matching.
- Execute inference on the official test set.
- Compute detection metrics.
- Compare hard cut and gradual transition performance.
- Document missing or invalid test videos, if any.

Deliverables:

- Per-video evaluation results.
- Aggregate benchmark metrics.
- Comparative figures.
- Evaluation protocol documentation.

Completion criteria:

- All available official test videos evaluated under
  the predefined protocol.
- Any deviation from the complete 500-video target
  explicitly documented.
- No test-based model selection or threshold tuning.

### Phase 15 - Computational Efficiency Analysis

Completed with reservations: repeated development-only timing and model inventory; see [Phase 15 report](phases/15_computational_efficiency_analysis.md).

Objective:

Characterize the computational cost of the proposed
architecture.

Activities:

- Measure model parameter count.
- Estimate computational complexity.
- Measure neural inference throughput.
- Measure end-to-end execution time.
- Measure GPU memory consumption.
- Document CPU and GPU configurations.
- Compare neural methods on equivalent hardware.
- Analyze accuracy-efficiency trade-offs.

Deliverables:

- Computational efficiency tables.
- Runtime measurements.
- Comparative figures.
- Resource consumption analysis.

Completion criteria:

- Timing boundaries clearly defined.
- Hardware differences explicitly documented.
- Efficiency claims supported by measurements.

### Phase 16 - Error Analysis

Completed with reservations: frozen official-test diagnostics and six qualitative examples; see [Phase 16 report](phases/16_error_analysis.md).

Objective:

Understand the limitations of the proposed model.

Activities:

- Analyze false positives.
- Analyze false negatives.
- Investigate hard cut detection failures.
- Investigate gradual transition detection failures.
- Inspect representative video examples.
- Investigate motion and illumination-related errors.
- Identify potential future improvements.

Deliverables:

- Qualitative examples.
- Error statistics.
- Limitations analysis.

Completion criteria:

- Major observed failure modes documented.
- No post-hoc test-based model tuning.

### Phase 17 - Reproducibility and Final Validation

Completed with reservations: archive integrity, regression suite and exact validation-video inference replay; see [Phase 17 report](phases/17_reproducibility_and_final_validation.md).

Objective:

Verify the consistency and reproducibility of the
completed implementation and experiments.

Activities:

- Validate final source code.
- Execute automated tests.
- Verify environment specifications.
- Verify dataset manifests.
- Verify model configuration and checkpoint metadata.
- Verify experimental results.
- Review repository contents.
- Document installation and execution procedures.
- Validate the inference demonstration.

Deliverables:

- Final validation report.
- Reproducibility instructions.
- Final repository checkpoint.

Completion criteria:

- Main implementation and results are traceable.
- Critical tests pass.
- Demonstration procedure is executable.
- Known limitations are documented.

### Phase 18 - Technical Report

Completed with reservations: 16-page scientific manuscript accepted by the author; see [Phase 18 report](phases/18_technical_report.md).

Objective:

Produce the final scientific and technical report.

Planned sections:

- Introduction.
- Multimedia context.
- Related work.
- Dataset.
- Proposed architecture.
- Implementation.
- Experimental methodology.
- Results.
- Computational efficiency.
- Limitations.
- Conclusions.
- References.

Completion criteria:

- Original contribution clearly identifiable.
- Architecture and training methodology documented.
- Scientific claims supported by experimental evidence.
- Relevant course concepts explicitly connected.

### Phase 19 - Presentation and Demonstration

Completed with reservations: 14-slide deck, separate speaker notes,
validated offline demonstration package and technical-question guide
archived. Actual timed rehearsal and examination not attested. See
[Phase 19 report](phases/19_presentation_and_demonstration.md).

Objective:

Prepare the final project presentation and demonstrate
the implemented model.

Activities:

- Prepare presentation slides.
- Explain the proposed architecture.
- Explain the implementation.
- Present training and validation results.
- Present comparative benchmark results.
- Present computational efficiency analysis.
- Prepare an inference demonstration.
- Prepare for technical questions.
- Rehearse the presentation.

Completion criteria:

- Original implementation clearly demonstrated.
- Technical design choices can be explained.
- Experimental results are accurately presented.
- Presentation and demonstration are ready.

## 6. Main Milestones

| Milestone | Target phase | Description |
|---|---|---|
| M1 | 01 | Development repository initialized |
| M2 | 05 | Dataset and preprocessing pipeline ready |
| M3 | 08 | Custom model implemented and validated |
| M4 | 10 | End-to-end GPU training verified |
| M5 | 12 | Final trained model available |
| M6 | 14 | Comparative benchmark completed |
| M7 | 17 | Implementation and experiments validated |
| M8 | 19 | Final presentation and demonstration ready |

## 7. Progression Rules

- Validate significant activities before dependent work.
- Preserve important milestones through Git commits.
- Record technical decisions and their rationale.
- Maintain one Markdown completion report per phase.
- Update STATUS.md after significant progress.
- Keep the official test set separate from development.
- Distinguish measured results from estimates.
- Avoid unnecessary infrastructure complexity.
- Prioritize the original model implementation.
- Document deviations from the planned roadmap.

The roadmap does not require every optional experiment
to be completed before the project can progress.

## 8. Current Constraints

- The author confirmed the applicable instructor prerequisite and authorized
  the frozen official test benchmark on 2026-12-25 (D099).
- Personal storage allowance is not yet established.
- Physical coverage verified for all 5916 nonempty source videos; one
  zero-byte training source exception is documented.
- PyTorch and TensorFlow CUDA execution verified on the tested V100;
  performance and memory are configuration-specific.
- Eight-epoch model and validation-selected settings are frozen; official
  evaluation covers all 500 test videos. No test-based selection or retuning.
- Phase 13 additional ablations remain deferred; no multiple-seed or wider
  external-dataset validation is claimed.
- Phase 17 audit verified traceability, not an independent full training
  replay or fresh environment rebuild.
- H100 access is not required for the archived presentation or offline playback.

See STATUS.md for the detailed limitations and scope of previous approvals.

## 9. Current Position

Latest completed phase:

    Phase 19 - Presentation and Demonstration

Status:

    COMPLETED WITH RESERVATIONS

All planned essential deliverables are archived. Phase 13 additional
ablations remain deferred. The report, 14-slide deck, separate spoken
notes and the validated recorded demonstration preserve the frozen
scientific results. Rehearsal timing and the actual examination are
not attested; there is no further scheduled experimental phase.

Detailed operational progress is maintained in STATUS.md.
