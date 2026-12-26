# Technical Decision Log

## 1. Purpose

This document records significant project decisions,
their rationale and their current status.

Decisions must remain traceable throughout development.

Proposed decisions must not be interpreted as finalized
technical specifications.

## 2. Decision Status

| Status | Meaning |
|---|---|
| CONFIRMED | Accepted project decision |
| PROPOSED | Candidate decision requiring validation |
| DEFERRED | Decision intentionally postponed |
| SUPERSEDED | Replaced by a subsequent decision |
| REJECTED | Considered but not adopted |

## 3. Decision Register

### Phase 00 - Cluster Resource Audit

| ID | Decision | Status |
|---|---|---|
| D001 | Create an independent project repository | CONFIRMED |
| D002 | Preserve the previous project repository | CONFIRMED |
| D003 | Target the complete ClipShots dataset | CONFIRMED |
| D004 | Use GPU acceleration for model training and neural inference | CONFIRMED |
| D005 | Use Micromamba for environment management | PROPOSED |
| D006 | Maintain one Markdown report per completed phase | CONFIRMED |
| D007 | Maintain technical documentation in English | PROPOSED |
| D008 | Initially use single-GPU training | PROPOSED |
| D009 | Use the verified V100 as the initial development GPU | PROPOSED |
| D010 | Store the dataset outside the Git repository | PROPOSED |
| D011 | Maintain independent experiment execution records | PROPOSED |
| D012 | Separate PyTorch and TensorFlow environments | PROPOSED |
| D013 | Selectively reuse verified supporting code | PROPOSED |
| D014 | Consider Python 3.11 for the new environment | SUPERSEDED |
| D015 | Preserve the previous project checkpoint | CONFIRMED |
| D016 | Initially retain the recorded baseline revisions | PROPOSED |
| D017 | Record declared and resolved software dependencies | PROPOSED |
| D018 | Keep previous and new experimental results separate | PROPOSED |
| D019 | Reuse existing ClipShots archives | PROPOSED |
| D020 | Construct validation exclusively from development data | PROPOSED |
| D021 | Perform dataset splitting at video level | PROPOSED |
| D022 | Investigate only_gradual supervision semantics | PROPOSED |
| D023 | Include no-transition videos in final evaluation | PROPOSED |
| D024 | Preserve original dataset annotations | PROPOSED |
| D025 | Do not redistribute original videos through Git | PROPOSED |

D003 represents a project target, not a verified guarantee
of complete physical dataset availability.

D004 applies to neural workloads. PySceneDetect retains
its standard CPU-based execution.

### Phase 01 - Repository Initialization

| ID | Decision | Status |
|---|---|---|
| D026 | Name the repository lightweight-shot-boundary-detection | CONFIRMED |
| D027 | Use main as the initial Git branch | CONFIRMED |
| D028 | Adopt a modular src-based repository structure | CONFIRMED |
| D029 | Separate original model code from external baseline integrations | CONFIRMED |
| D030 | Preserve initial empty directories using .gitkeep | CONFIRMED |
| D031 | Exclude large generated artifacts from Git | CONFIRMED |
| D032 | Selectively version scientific results and experiment metadata | CONFIRMED |
| D033 | Use VS Code Remote SSH as the development interface | CONFIRMED |
| D034 | Use PyTorch as the primary deep learning framework | CONFIRMED |
| D035 | Investigate a lightweight CNN and temporal convolution architecture | PROPOSED |
| D036 | Investigate three-class frame-level prediction | PROPOSED |
| D037 | Initially train the custom model from random initialization | PROPOSED |
| D038 | Separate smoke, pilot and full training stages | CONFIRMED |
| D039 | Prioritize the original implementation over optional experiments | CONFIRMED |
| D040 | Exclude GUI development from the current project scope | CONFIRMED |
| D041 | Select the repository license | DEFERRED |
| D042 | Configure the remote Git repository | DEFERRED |
| D043 | Configure Git author identity locally before the first commit | CONFIRMED |
| D044 | Keep instructor approval as a prerequisite for substantive development, subject to the scoped author-authorized exceptions in D052, D061, D076 and D083 | CONFIRMED |
| D045 | Compare one custom trained detector against PySceneDetect and pretrained TransNetV2 | CONFIRMED |
| D046 | Use validated local ClipShots annotations and recorded provenance as the experimental reference | CONFIRMED |
| D047 | Investigate noncausal dilated temporal convolution and explicit embedding differences | PROPOSED |
| D048 | Use common one-to-one event matching and report type-aware metrics only for compatible outputs | PROPOSED |
| D049 | Freeze model configuration, baseline settings and evaluation rules before final test evaluation | PROPOSED |
| D050 | Separate model-only and end-to-end inference measurements and document CPU and GPU execution conditions | PROPOSED |
| D051 | Treat supplemental and synthetic supervision as controlled optional experiments using development data only | PROPOSED |
| D052 | Authorize Phase 03 dataset acquisition before the instructor response without treating approval as received | CONFIRMED |
| D053 | Use the consolidated checksum-pinned ClipShots dataset manifest as the physical dataset inventory | CONFIRMED |
| D054 | Preserve unavailable source-video identities in the manifest and exclude unavailable files from the usable video collection | CONFIRMED |
| D055 | Adopt zero-based closed event intervals and arrival-frame supervision, mapping gradual targets to begin+1 through end | CONFIRMED |
| D056 | Exclude invalid event geometry and mask ambiguous supervised targets without fabricating annotation repairs | CONFIRMED |
| D057 | Keep one deterministic representative for identical annotation duplicates and exclude all conflicting duplicate copies from active supervised development | CONFIRMED |
| D058 | Use reference-based primary supervision while distinguishing unmarked reference labels from manually verified negatives | CONFIRMED |
| D059 | Keep only_gradual separate under positive-only partial supervision, without assuming that unmarked frames are negatives | CONFIRMED |
| D060 | Freeze the checksum-pinned version-one 90/10 stratified development split with seed 42, unique active content hashes and all 500 official test videos preserved | CONFIRMED |
| D061 | Authorize Phase 05 preprocessing before the instructor response without treating instructor approval as received | CONFIRMED |
| D062 | Adopt display-aware RGB letterboxing at 64 x 36 as the initial preprocessing candidate, retaining alternative resolutions for development-only ablation | CONFIRMED |
| D063 | Implement independent hard-cut and gradual-transition arrival targets and boolean supervision masks, preserving first-frame exclusion, invalid-region ambiguity and positive-only supplemental supervision | CONFIRMED |
| D064 | Adopt an initial 256-position temporal window with 63 left-context, 131 disjoint core and 62 right-context positions, subject to model boundary and receptive-field validation | CONFIRMED |
| D065 | Keep exhaustive training membership as the primary candidate, preserve complete validation membership and retain rotating deterministic stratified subsets as an optional experiment | CONFIRMED |
| D066 | Use sequential FFmpeg RGB decoding and bounded streaming as the primary preprocessing approach, based on output equivalence and lower observed memory requirements | CONFIRMED |
| D067 | Use an iterable role-isolated dataset and contiguous uint8 BTCHW batch collation with explicit identifiers and preserved final partial batches | CONFIRMED |
| D068 | Pin preprocessing configuration and evidence checksums, retaining the consolidated JSON descriptor as a provenance reference until runtime configuration is integrated | CONFIRMED |
| D069 | Adopt a shared lightweight spatial CNN with inverted residual blocks, frame-local normalization and 128-dimensional embeddings as the initial custom architecture candidate | CONFIRMED |
| D070 | Fuse learned frame embeddings with explicit absolute adjacent-frame embedding differences through a 64-dimensional projection; retain an embedding-only ablation candidate | CONFIRMED |
| D071 | Adopt five noncausal residual temporal convolutional blocks with dilations 1/2/4/8/16 and a 126-frame raw receptive field compatible with the 63/131/62 window partition | CONFIRMED |
| D072 | Use two independent classification logits and masked BCE-with-logits with active-channel reduction, initial square-root negative-to-positive class weighting and no optimizer update for all-masked batches | CONFIRMED |
| D073 | Require intermediate temporal masking and full-model versus stitched-window numerical equivalence as model correctness gates | CONFIRMED |
| D074 | Decode video-level probabilities into deterministic hard-cut and gradual intervals after stitching, with development-only threshold calibration | CONFIRMED |
| D075 | Consolidate the initial architecture, component checksums and analytical complexity estimates while deferring actual runtime configuration, GPU measurements and final experimental selection | CONFIRMED |

### Phase 07 - Model Implementation

| ID | Decision | Status |
|---|---|---|
| D076 | Authorize Phase 07 model implementation and smoke testing before the instructor response, without establishing instructor approval or authorizing full training | CONFIRMED |
| D077 | Adopt the dedicated sbd-torch environment with Python 3.10.22 and PyTorch 2.14.1+cu126, validated on the V100, while preserving the previous environments | CONFIRMED |
| D078 | Implement the initial v1 architecture as reusable PyTorch package modules, with 183474 actual trainable parameters and two independent raw classification logits | CONFIRMED |
| D079 | Use the implemented weighted masked BCE-with-logits with pre-loss mask exclusion and active-channel reduction; require optimizer-update exclusion for all-masked batches in the future training loop | CONFIRMED |
| D080 | Construct the supported v1 model and primary loss from the immutable checksum-verified architecture configuration; reject unsupported or modified configuration artifacts | CONFIRMED |
| D081 | Retain intermediate temporal masking and the 63/131/62 window partition following synthetic full-model CUDA equivalence validation; require real-data integration checks before final inference | CONFIRMED |
| D082 | Preserve resolved environment inventories, persistent GPU validation entrypoints and compact execution evidence; distinguish synthetic memory observations from actual training and inference benchmarks | CONFIRMED |

### Phase 08 - Model Testing

| ID | Decision | Status |
|---|---|---|
| D083 | Prioritize essential Phase 08 integration tests and proceed toward the training pipeline and bounded smoke and pilot experiments without treating instructor approval or full training authorization as received | CONFIRMED |
| D084 | Extend sbd-torch with pinned OpenCV and reuse the validated sbd-ml FFmpeg executables without changing the existing PyTorch and NumPy versions | CONFIRMED |
| D085 | Accept the sampled real-development integration and model-weight checkpoint restoration as the initial implementation correctness gate while deferring full optimizer resume and training performance validation | CONFIRMED |
| D086 | Adopt deterministic video-grouped epoch plans, masked training metrics, AdamW and atomic complete-state checkpoints with periodic resume | CONFIRMED |
| D087 | Accept controlled real-data smoke optimization and checkpoint resume plus fixed-batch memorization as implementation sanity checks, not detector accuracy | CONFIRMED |
| D088 | Compare two seeded bounded pilot experiments with identical membership and hyperparameters except gradual positive weighting; use development frame AP for diagnostic selection | CONFIRMED |
| D089 | Retain original positive weights 14.19 and 7.52 after inverse-frequency gradual weighting degraded frame AP in both channels | CONFIRMED |
| D090 | Select FP32 batch size 16, AdamW learning rate 0.0003, constant scheduler and eight full primary-development epochs with a 24-hour walltime budget | CONFIRMED |
| D091 | Authorize the specific eight-epoch full-training run before the instructor response, without treating instructor approval as received or authorizing official test evaluation | CONFIRMED |
| D092 | Accept the completed eight-epoch FP32 primary-development run and preserve its checkpoints and measured training evidence | CONFIRMED |
| D093 | Use validation-only joint calibration of epoch 6 and epoch 8 with one-to-one type-aware inclusive-overlap event matching and macro event F1 selection | CONFIRMED |
| D094 | Freeze the selected epoch-8 trained candidate with hard threshold 0.9, gradual threshold 0.7 and merge gap 2; prohibit test-based tuning | CONFIRMED |
| D095 | Defer additional Phase 13 ablations while retaining the bounded Phase 11 pilot evidence | CONFIRMED |
| D096 | Apply the same type-aware event matching and macro F1 selection criterion to the three development-validation candidates | CONFIRMED |
| D097 | Preserve the distinct validated baseline preprocessing and event conversion, and the separate TensorFlow GPU environment | CONFIRMED |
| D098 | Freeze B01 threshold 35, B02 threshold 0.2 and the Phase 12 M01 candidate before official test inference; retain default-setting validation results and prohibit test tuning | CONFIRMED |
| D099 | Record the author's confirmation of the applicable instructor prerequisite and explicit authorization of the frozen official test benchmark on 2026-12-25 | CONFIRMED |
| D100 | Accept the complete common-protocol official test results without further test tuning; keep operational timing provisional until Phase 15 | CONFIRMED |
| D101 | Use a deterministic 12-video development timing sample, three repetitions and sequential neural inference on one V100; verify direct PySceneDetect output equivalence outside timing | CONFIRMED |
| D102 | Record measured throughput, synthetic latency and trainable parameters with explicit native context and device differences; do not infer unaudited baseline MAC or FLOP counts | CONFIRMED |
| D103 | Accept the recovered Phase 15 measurements with reservations on cache state, node sharing, allocator comparability and fixed measurement order; preserve frozen test results and defer broader resource comparisons | CONFIRMED |
| D104 | Perform post-hoc error analysis exclusively on the frozen benchmark archives with unchanged one-to-one matching and no new inference or test-based tuning | CONFIRMED |
| D105 | Report paired reference outcomes, gradual duration bins, per-video distributions, conditional localization and unmatched geometric categories as descriptive diagnostics | CONFIRMED |
| D106 | Document six deterministic AI-assisted visual examples with explicit uncertainty; retain reference labels and preserve raw review materials outside Git | CONFIRMED |
| D107 | Validate source, data manifests, environment inventories and archived results without repeating full training or official-test inference | CONFIRMED |
| D108 | Use the predetermined Phase 08 validation video for frozen-model inference replay and a silent frame-indexed demonstration; preserve exact event and probability agreement | CONFIRMED |
| D109 | Archive the final validation evidence and external-artifact recovery instructions with explicit limits on clean environment rebuilding, full payload rehash and retraining reproducibility | CONFIRMED |
| D110 | Archive the author-accepted English scientific manuscript as editable LaTeX, source figure data and the compiled PDF; retain explicit AI-assisted drafting and experimental qualifications | CONFIRMED |
| D111 | Close Phase 18 without new training, test inference or calibration; align the roadmap and status with the frozen results and preserve Phase 13 deferral | CONFIRMED |
| D112 | Archive an author-approved 14-slide English presentation with separate Italian speaker notes, estimated 14:10 duration within the 15-minute limit, and a technical-question guide; retain AI-assisted preparation disclosure | CONFIRMED |
| D113 | Keep the separately verified recorded Phase 17 demonstration offline and outside Git as a checksum-verified archive; do not treat its single-video outcome or runtime as an independent benchmark | CONFIRMED |
| D114 | Consolidate Phase 19 with reservations, preserve Phase 13 deferral and frozen experimental evidence, and distinguish prepared materials from a timed rehearsal or completed examination | CONFIRMED |

## 4. Decision Rationale

### 4.1 Independent Repository

Related decisions: D001, D002, D015, D026.

The previous project represents a completed comparative
benchmark and must remain independently accessible.

The new repository establishes a separate development
history focused on an original neural implementation.

Previous repository:

    /home/v.bucciero/projects/shot-boundary-detection

Recorded checkpoint:

    94c8715ce34d022482e9e1f4ffc0dbf2e96dda90

### 4.2 Dataset and Evaluation Integrity

Related decisions: D003, D019-D025.

The complete official ClipShots dataset is the target.

The existing archive parts should be reused where possible
to avoid unnecessary downloads and storage duplication.

The official test set must remain separate from model
training and configuration selection.

Annotation anomalies and supervision ambiguities must be
investigated before generating training labels.

Videos without annotated transitions should be retained
in evaluation unless a documented validity issue prevents
their inclusion.

### 4.3 GPU and HPC Strategy

Related decisions: D004, D008, D009, D011.

Initial development should use the verified V100 GPU.

The project must not depend on access to the H100 partition.

Single-GPU execution is the initial strategy because
distributed training would introduce additional complexity
without an established requirement.

SLURM accounting is disabled, so experiment metadata
must be collected independently.

### 4.4 Software Environment Isolation

Related decisions: D005, D012, D014, D017, D034.

Separate software environments are proposed to reduce
dependency conflicts between PyTorch and TensorFlow.

Existing environments from the previous project must
remain unchanged.

Phase 07 selected Python 3.10.22 and PyTorch 2.14.1+cu126
for the separate sbd-torch environment, superseding the
earlier Python 3.11 candidate in D014.

The selected framework was validated on the V100 under D077.
The existing preprocessing environment remains separate.
Full multimedia integration and TensorFlow GPU validation
remain pending.

### 4.5 Original Implementation

Related decisions: D013, D029, D035-D037.

The primary project contribution is a custom neural
architecture implemented and trained independently.

Existing supporting code may be reused after review,
but external baseline models must remain clearly
distinguishable from the original contribution.

CNN-based spatial extraction and temporal convolutions
represent the initial architectural direction.

The final model design remains open.

### 4.6 Repository Organization

Related decisions: D010, D027-D032.

The repository separates source code, configurations,
baseline integrations, tests, documentation and results.

Large datasets, checkpoints, logs and generated binary
artifacts must remain outside Git version control.

Selected scientific results and reproducibility metadata
may be committed after content and size review.

Git ignore rules do not replace pre-commit inspection.

### 4.7 Training and Experimental Priorities

Related decisions: D038-D040.

Smoke training must establish implementation correctness
before expensive experiments.

Pilot training must establish practical resource
requirements and training configurations.

Full training must use configurations selected without
consulting the official test results.

Optional ablation studies and multiple-seed experiments
must not prevent completion of the primary contribution.

GUI development is outside the current project scope.

### 4.8 Documentation and Development Workflow

Related decisions: D006, D007, D033.

Development is performed through VS Code Remote SSH.

Each completed phase must have a dedicated Markdown
report containing activities, evidence, decisions,
results and remaining limitations.

The current project state is maintained in STATUS.md.

English is the current documentation convention.

### 4.9 Deferred Repository Decisions

Related decisions: D041-D043.

The project license has not yet been selected.

No Git remote has been configured.

Git author identity has been configured locally.
The effective author and committer identities have been
verified before the initial commit.

Global Git configuration must not be modified unnecessarily.

### 4.10 Instructor Approval

Related decision: D044.

The revised project direction has been submitted to the
instructor for approval.

Repository preparation may proceed, but substantive
model development and expensive computational activities
remain subject to approval and technical prerequisites.

The project author explicitly authorized the scoped Phase 03
dataset acquisition (D052), Phase 05 preprocessing (D061)
and Phase 07 implementation and smoke testing (D076)
before receiving the instructor response.

These authorizations do not establish instructor approval
or automatically extend to later substantive development
and complete model training.

### 4.11 Validated Preprocessing Candidate

Related decisions: D062-D068.

Phase 05 implemented the data-level supervision and preprocessing
policy established during dataset analysis.

The initial 64 x 36 spatial candidate and 256-position temporal
window have been validated as data representations, not as final
accuracy-optimized model hyperparameters.

The bounded streaming strategy is preferred because it preserves
sample content while reducing retained frame payload and measured
Python process memory in the preliminary CPU benchmark.

Exhaustive membership remains the primary training candidate.
Optional stratified membership and positive-only supplemental
supervision remain separate experimental choices.

Phase 07 implemented the masked model objective and verified
synthetic model boundary behavior. Real-video framework integration,
batch scheduling and GPU training performance require subsequent
validation.

See [Phase 05 report](phases/05_data_preprocessing.md).

### 4.12 Initial Model Architecture Candidate

Related decisions: D047, D069-D075.

The initial model uses a shared lightweight spatial encoder,
explicit embedding differences and a noncausal residual TCN.

The analytical trainable parameter estimate is 183474.
The raw-frame receptive field is 126 frames.

Independent hard-cut and gradual-transition logits preserve
compatibility with the Phase 05 supervision policy.

The masked loss and temporal boundary policy passed the
Phase 06 numerical reference checks. Phase 07 subsequently
validated actual PyTorch gradients, full-model synthetic
equivalence and V100 CUDA execution.

The postprocessing reference defines deterministic initial
event reconstruction rules. Final thresholds and evaluation
matching rules remain subject to development validation.

The consolidated architecture descriptor remains an immutable
Phase 06 design snapshot. Phase 07 implements a strict runtime
loader for the supported v1 configuration without modifying
the historical specification.

Phase 06 conceptual design does not establish instructor
approval or extend previous author authorizations to
substantive model implementation and training.

See [Model architecture](MODEL_ARCHITECTURE.md).

See [Phase 06 report](phases/06_architecture_design.md).

### 4.13 Verified Initial Model Implementation

Related decisions: D076-D082.

The original v1 architecture has been implemented independently
in PyTorch using reusable spatial and temporal modules.

The actual trainable parameter count is 183474, matching the
analytical architecture estimate.

The dedicated sbd-torch environment and synthetic complete
model execution were verified on the V100.

The runtime model loader checks the pinned design and referenced
artifacts before constructing the supported model and loss.

Actual masked gradients and temporal window reconstruction
passed synthetic CPU and CUDA checks.

Complete model GPU validation passed for eight sequence
lengths, with a maximum reported absolute error of 1.907e-06.

The measured peak allocated memory of approximately 407.38 MiB
and reserved memory of 518 MiB describe a synthetic single-window
backward test without an optimizer update.

The initial implementation is not a trained or final
experimentally selected model. Real-video integration,
checkpoint behavior, optimizer updates, experimental
configuration selection and final evaluation remain pending.

See [Phase 07 report](phases/07_model_implementation.md).

See [GPU validation evidence](evidence/phase07/model_gpu_validation_36586.json).

### 4.14 Training Pipeline and Controlled Experiments

Related decisions: D086-D091.

The training loop implements deterministic video-grouped plans,
optimizer/scheduler and RNG restoration, atomic checkpoints and
active-channel masked BCE. Controlled resume completed on real
development data. Fixed-batch F1 reached 1.0 for both channels;
this is a memorization check, not a generalization result.

Two identical-membership pilots differed only in the gradual
positive weight (7.52 versus 56.59). Pilot v1 had higher frame AP
for both channels, so the original loss is retained. The gradual
channel remains weak and final event calibration is deferred.

The author approved the eight-epoch full run with a 24-hour
walltime budget. The official test remains excluded and instructor
approval is not established.

See [Phase 09](phases/09_training_pipeline.md),
[Phase 10](phases/10_smoke_training.md), and
[Phase 11](phases/11_pilot_training.md).

### 4.15 Full Training and Validation Event Calibration

Related decisions: D092-D094.

Eight epochs and 81360 optimizer updates completed. Selection among
two checkpoint candidates and 600 grid configurations favors epoch 8.
One-to-one inclusive-overlap matching retains shared endpoints and
aggregates counts per type. Macro validation event F1 is 0.722708.
This is development selection, not unbiased test performance.
The candidate and calibration evidence are frozen for subsequent
benchmarking; no official test inference is authorized here.

See [Phase 12 report](phases/12_full_training.md).

### 4.16 Comparative Benchmark Preparation

D095-D098 record the deferral, common validation comparison, runtime validation and frozen benchmark settings. Official test execution is not authorized by these decisions.

### 4.17 Official Test Benchmark Closure

D099-D100 record the author-confirmed authorization and completed common-protocol
test benchmark. All 500 videos were processed; the calibrated configurations
remain frozen. M01 leads hard, macro and both micro F1 metrics; B02 leads
gradual F1. Phase 15 will address controlled efficiency measurements.

### 4.18 Computational Efficiency Analysis

D101-D103 establish the repeated development-only efficiency protocol,
corrected metadata collection and qualified interpretation. M01 leads measured
throughput and has substantially fewer trainable parameters than B02.
Operational memory does not follow parameter count alone. The accuracy
comparison remains based on the frozen official test, and no new test
selection is permitted.

### 4.19 Error Analysis

D104-D106 fix the post-hoc diagnostic scope and descriptive interpretation.
The six selected examples illustrate potential limitations, not causal proof
or estimates of visual failure prevalence. Reference labels, trained weights,
and official benchmark settings remain unchanged.

### 4.20 Reproducibility and Final Validation

D107-D109 preserve the original experimental artifacts and distinguish
reproduced archive metrics and one exact inference replay from a new full
training run or independent environment rebuild. The frozen official benchmark
remains unchanged and no test-based tuning is permitted.

### 4.21 Technical Report

D110-D111 record the author-accepted technical report and its traceable
source assets. The frozen results, model checkpoint, protocol, and historical
phase reports remain unchanged. The report documents the tested deployments,
the limits of the evaluation convention, deferred ablations, and the difference
between evidence reproduction and full independent experimental replication.

See [Phase 18 report](phases/18_technical_report.md).

### 4.22 Presentation and Demonstration

D112-D114 record the 14-slide presentation, speaker notes, separately
packaged validation replay and technical preparation. The 15-minute
limit is a planned duration, not a measured rehearsal. No new
experiment or test-based tuning was performed. The examination is not
attested and the additional ablations remain deferred.

See [Phase 19 report](phases/19_presentation_and_demonstration.md).

## 5. Decision Maintenance

New significant decisions should receive sequential IDs.

Changes to existing decisions must be documented rather
than silently replacing their original rationale.

Experimental decisions should reference supporting
measurements when available.

The next available decision identifier is D115.
