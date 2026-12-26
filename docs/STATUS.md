# Project Status

## 1. Current State

| Field | Value |
|---|---|
| Last update | 2026-12-26 |
| Latest completed phase | 19 - Presentation and Demonstration |
| Next planned phase | NONE - ROADMAP DELIVERABLES CONSOLIDATED |
| Phase 12 status | COMPLETED WITH RESERVATIONS |
| Phase 14 status | COMPLETED WITH RESERVATIONS |
| Phase 15 status | COMPLETED WITH RESERVATIONS |
| Phase 16 status | COMPLETED WITH RESERVATIONS |
| Phase 17 status | COMPLETED WITH RESERVATIONS |
| Phase 18 status | COMPLETED WITH RESERVATIONS |
| Phase 19 status | COMPLETED WITH RESERVATIONS |
| Instructor approval | AUTHOR CONFIRMED APPLICABLE PREREQUISITE ON 2026-12-25 |
| Repository | lightweight-shot-boundary-detection |
| Branch | main |
| Initial commit | 726f609ed2c1985d5f4cbb519204ab712aee9861 |
| Git remote | NOT CONFIGURED |
| Model implementation | IMPLEMENTED; REAL DEVELOPMENT INTEGRATION PASSED |
| Model training | COMPLETED; EPOCH 8 SELECTED ON VALIDATION |
| Final evaluation | COMPLETED; 500/500 OFFICIAL TEST VIDEOS |

## 2. Phase Progress

| Phase | Activity | Status |
|---|---|---|
| 00 | Cluster Resource Audit | COMPLETED WITH RESERVATIONS |
| 01 | Repository Initialization | COMPLETED |
| 02 | State of the Art | COMPLETED |
| 03 | Dataset Acquisition | COMPLETED WITH RESERVATIONS |
| 04 | Dataset Analysis | COMPLETED WITH RESERVATIONS |
| 05 | Data Preprocessing | COMPLETED WITH RESERVATIONS |
| 06 | Architecture Design | COMPLETED WITH RESERVATIONS |
| 07 | Model Implementation | COMPLETED WITH RESERVATIONS |
| 08 | Model Testing | COMPLETED WITH RESERVATIONS |
| 09 | Training Pipeline | COMPLETED WITH RESERVATIONS |
| 10 | Smoke Training | COMPLETED WITH RESERVATIONS |
| 11 | Pilot Training | COMPLETED WITH RESERVATIONS |
| 12 | Full Training | COMPLETED WITH RESERVATIONS |
| 13 | Ablation Studies | DEFERRED |
| 14 | Full Comparative Benchmark | COMPLETED WITH RESERVATIONS |
| 15 | Computational Efficiency Analysis | COMPLETED WITH RESERVATIONS |
| 16 | Error Analysis | COMPLETED WITH RESERVATIONS |
| 17 | Reproducibility and Final Validation | COMPLETED WITH RESERVATIONS |
| 18 | Technical Report | COMPLETED WITH RESERVATIONS |
| 19 | Presentation and Demonstration | COMPLETED WITH RESERVATIONS |

## 3. Current Phase Progress

| Step | Activity | Status |
|---|---|---|
| 09.1 | Reproducible training configuration and loop | COMPLETED |
| 09.2 | Optimizer/checkpoint resume and logging | COMPLETED WITH RESERVATIONS |
| 10.1 | Bounded smoke and fixed-batch sanity control | COMPLETED WITH RESERVATIONS |
| 11.1 | Controlled pilot comparison and threshold diagnostics | COMPLETED WITH RESERVATIONS |
| 12.1 | Full configuration and author authorization | COMPLETED |
| 12.2 | Full run, validation and checkpoints | COMPLETED |
| 12.3 | Development-only checkpoint selection and calibration | COMPLETED |
| 12.4 | Freeze candidate, curves and evidence | COMPLETED WITH RESERVATIONS |
| 13.1 | Additional ablation experiments | DEFERRED |
| 14.1 | Baseline environment and GPU validation | COMPLETED |
| 14.2 | Common development-only calibration and settings freeze | COMPLETED |
| 14.3 | Official test inference and comparative results | COMPLETED |
| 14.4 | Integrity checks and evidence consolidation | COMPLETED WITH RESERVATIONS |
| 15.1 | Common development timing protocol and repeated runs | COMPLETED |
| 15.2 | Neural parameter counts, memory and synthetic latency | COMPLETED WITH RESERVATIONS |
| 15.3 | Evidence, plots and documentation | COMPLETED |
| 16.1 | Frozen benchmark error accounting and paired outcomes | COMPLETED |
| 16.2 | Duration, localization and unmatched geometry | COMPLETED |
| 16.3 | Qualitative contact-sheet review and limitations | COMPLETED WITH RESERVATIONS |
| 16.4 | Integrity, regression and documentation | COMPLETED |
| 17.1 | Source, data, environment and experiment audit | COMPLETED |
| 17.2 | Regression and reference equivalence | COMPLETED |
| 17.3 | Deterministic validation video demonstration | COMPLETED |
| 17.4 | Recovery guide, evidence and reservations | COMPLETED WITH RESERVATIONS |
| 18.1 | Scientific manuscript and evidence traceability | COMPLETED |
| 18.2 | LaTeX source, compilation and visual review | COMPLETED |
| 18.3 | Author acceptance and archival consolidation | COMPLETED WITH RESERVATIONS |
| 19.1 | Fourteen-slide scientific deck and separate timed speaker notes | COMPLETED |
| 19.2 | Offline recorded inference demonstration and package integrity | COMPLETED |
| 19.3 | Technical questions and oral preparation guide | COMPLETED |
| 19.4 | Actual timed rehearsal and examination | PENDING; NOT ATTESTED |
| 19.5 | Archival consolidation and frozen-evidence preservation | COMPLETED WITH RESERVATIONS |

Training job 36684 completed 81360 updates over eight epochs.
Validation capture 36806 and calibration 36814 passed.

## 4. Latest Verified Results

### Phase 00

- HPC resource audit completed with reservations.
- NVIDIA Tesla V100-SXM2-32GB access verified.
- GPU verification job: 36052.
- SLURM accounting storage disabled.
- Existing ClipShots archive parts identified.
- Combined archive size: 48,303,763,769 bytes.
- Official annotation inventory: 5917 videos.
- Official test inventory: 500 videos.
- JSON and TXT filename sets match for all three splits.
- No duplicate filenames within the official lists.
- No filename overlap between official splits.
- Complete physical video coverage was still unverified in Phase 00; Phase 03 subsequently verified all available videos with one source exception.

### Phase 01

- Independent local Git repository initialized.
- Initial branch: main.
- Project directory structure created.
- 37 project subdirectories created.
- 29 .gitkeep files initially created.
- 28 .gitkeep files retained after importing the Phase 00 report.
- Git ignore validation: 21 expected classifications matched.
- README.md created and previewed by the project author.
- PROJECT_CONTEXT.md created.
- ROADMAP.md created.
- Roadmap phase count verified: 20.
- Roadmap statistics: 756 lines, 2634 words, 19177 bytes.

- DECISIONS.md and STATUS.md created.
- 44 unique technical decisions recorded.
- Phase 00 and Phase 01 reports imported and checksum-validated.
- Repository structure validated: 38 directories.
- Final pre-checkpoint inventory: 36 files.
- Previous repository branch, HEAD and working tree verified.
- No personal SLURM jobs observed during final validation.
- Local Git author and committer identities verified.

Structural documentation validation and staged-content
checks have been completed.

- Initial root commit created and validated.
- 36 tracked files and 2520 inserted lines.
- Working tree clean after the initial commit.
- Both phase report checksums preserved.
- Previous repository checkpoint and Git status unchanged.
- Six intentional Markdown hard line breaks retained.
- No matches in the preliminary credential scan.

Initial checkpoint:

    726f609ed2c1985d5f4cbb519204ab712aee9861

### Phase 02

- Seven scientific papers reviewed.
- Relevant Multimedia course material examined.
- Classical and deep-learning approaches compared.
- Preliminary lightweight CNN and noncausal TCN architecture motivated.
- Illustrative kernel weight count: 180144.
- Illustrative TCN receptive field: 125 feature positions.
- Local ClipShots annotation discrepancies documented.
- Dataset leakage and annotation completeness risks identified.
- Experimental and computational evaluation requirements outlined.
- Seven additional project decisions registered.
- Phase 02 report imported and checksum-validated.
- All historical phase report checksums preserved.
- No new model implementation or training performed.

The architecture and analytical parameter estimates are
preliminary and have not yet been experimentally validated.

### Phase 03

- Existing three-part ClipShots archive reused.
- Combined archive size: 48303763769 bytes.
- Gzip integrity and complete archive inventory verified.
- Annotation inventory: 5917 records.
- Exact archive filename coverage: 5917/5917.
- One zero-byte source video documented: train/5186782609.mp4.
- Original selective extraction software implemented.
- Extraction unit tests: 21/21 passed on the cluster.
- Physical extraction: 5916 nonempty videos.
- Independent video SHA-256 verification: 5916/5916.
- Original annotation digests preserved: 3/3.
- Metadata validation: 5916/5916.
- Full strict video decoding: 5916/5916.
- Verified test videos: 500/500.
- Total decoded frames: 32672418.
- Extracted video payload: 49235441480 bytes.
- Consolidated manifest: 5917 records, including the unavailable video.
- No training, model implementation or SBD benchmark performed.
- Instructor approval remains pending; dataset acquisition was
  explicitly authorized by the project author.

Canonical dataset manifest SHA-256:

    f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00

The physical dataset is available at:

    $HOME/datasets/clipshots

Availability and decodability do not establish annotation validity
or training eligibility. Per-video annotation analysis was subsequently
performed in Phase 04.

### Phase 04

- Source annotation records: 5917.
- Exact annotated/decoded frame-count matches: 5916/5916.
- Raw interval entries: 166522.
- Valid interval entries: 166408.
- Invalid interval entries: 114.
- Valid hard cuts: 126895.
- Valid gradual transitions: 39513.
- Unique available video content hashes: 5897.
- Exact duplicate-content groups: 19.
- Duplicate groups with identical annotations: 11.
- Duplicate groups with conflicting valid intervals: 8.
- Cross-official-split exact duplicate groups: 0.
- Excluded conflicting records: 16.
- Excluded redundant records: 11.
- Excluded unavailable records: 1.
- Training videos: 3273.
- Validation videos: 364.
- Supplemental candidate videos: 1752.
- Official test videos: 500.
- Active candidate frames: 32563036.
- Deterministic validation fraction: 10 percent.
- Split seed: 42, using seeded SHA-256 ranking.
- Split generation repeated with identical output bytes.
- Five statistical figures generated in PNG and PDF formats.
- All five phase report checksums verified.
- Five Phase 04 Python scripts passed syntax checks.
- Previous repository checkpoint and Git working tree preserved.
- No model implementation, training or evaluation performed.

Development split manifest SHA-256:

    1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff

Development split summary SHA-256:

    2c54ddfbf16847c3271df264eb08eeec8bcf7652e9c71e71b13774765d2e6c36

The split is frozen at version one. Reference annotations are not
guaranteed complete, and exact file hashes do not detect recoded
or visually similar duplicates. Target and mask implementation
was subsequently completed during Phase 05 at the data level.

### Phase 05

- Existing sbd-ml preprocessing environment reused.
- Python 3.10.22, FFmpeg 9.0.2, NumPy 2.2.6 and OpenCV 4.12.0.
- Display geometry inspected for all 5889 active videos.
- Initial candidate: 64 x 36 RGB uint8 letterbox.
- Training display-aware frame-weighted canvas utilization: approximately 85.07 percent.
- All 5389 development videos processed in the target audit.
- Hard-cut and gradual-transition targets and masks implemented.
- Training effective hard positives: 104250.
- Training effective gradual positives: 366415.
- Supplemental effective hard positives: 4519.
- Supplemental effective gradual positives: 108675.
- Supplemental supervised negatives: zero in both channels.
- Initial window configuration: 256 input positions and 131 core positions.
- Development temporal index: 226462 windows.
- Eligible training windows: 162717.
- Eligible validation windows: 18049.
- Eligible supplemental windows: 7358.
- Deterministic 30000-window sampling simulation achieved full eligible training coverage in eight epochs.
- Sequential FFmpeg decoder and bounded frame buffer implemented.
- Synthetic variable-frame-rate decoder validation passed.
- Real decoder and full pipeline validation: five videos and 17994 frames.
- Full pipeline windows verified: 140.
- Two sparse replay windows matched exhaustive outputs byte for byte.
- CPU preprocessing benchmark: nine videos, 30966 frames and 241 windows per run.
- Two repetitions per decoding/cache strategy; all output signatures identical.
- Streaming median throughput: 979.724 core frames per second.
- Per-video RAM cache median throughput: 983.477 core frames per second.
- Maximum retained frame payload: 1769472 bytes streaming versus 57411072 bytes RAM cache.
- Bounded streaming selected as the primary preprocessing candidate.
- Iterable multi-video dataset and uint8 BTCHW batch collation implemented.
- Dataset interface real integration: six videos, 55 windows, 15 batches.
- Full validation membership preserved; supplemental supervision remains positive-only.
- Phase 05 unit tests: 127/127 passed.
- Full repository unit-test regression: 148/148 passed.
- Unified preprocessing configuration and all pinned evidence verified.
- Phase 05 Slurm validation wrapper created and syntax-checked; wrapper execution not yet verified.
- All six phase report checksums verified.
- Previous repository checkpoint and Git working tree preserved.
- No model implementation, training or final evaluation performed.

Development window index SHA-256:

    e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316

Unified preprocessing configuration SHA-256:

    9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92

Phase 05 preprocessing benchmark evidence SHA-256:

    5d230dbbf815a20772580600a350325a738cbaed1eba0ebee36d45614a0bcc68

The implementation has been validated at the data level. The input
resolution, temporal context, sampling and storage strategy are initial
experimental candidates. Actual model receptive-field equivalence,
masked loss, GPU throughput, batch scheduling and final test inference
remain to be established.

See [Phase 05 report](phases/05_data_preprocessing.md).

### Phase 06

- Shared lightweight spatial CNN specified.
- Spatial encoder trainable parameters: 42672 (analytical).
- Explicit temporal embedding differences specified.
- Temporal fusion trainable parameters: 16512 (analytical).
- Five noncausal residual TCN blocks specified.
- Temporal network trainable parameters: 124160 (analytical).
- Feature receptive field: 125 positions.
- Raw-frame receptive field: 126 frames.
- Two independent hard-cut and gradual-transition logits selected.
- Classification head trainable parameters: 130 (analytical).
- Initial weighted masked BCE reference validated numerically.
- All-masked update exclusion specified.
- Supplemental supervision disabled in the primary candidate.
- Synthetic full/chunked boundary equivalence: eight lengths passed.
- Maximum masked-reference absolute error: 4.441e-16.
- Unmasked negative control demonstrated boundary contamination.
- Event postprocessing reference: nine checks passed.
- Total analytical trainable parameters: 183474.
- Analytical kernel weights: 180080.
- Analytical normalization parameters: 3392.
- Analytical bias parameters: 2.
- Analytical MAC per input position: 3491968.
- Analytical MAC per 256-position window: 893943808.
- Theoretical FP32 parameter memory: approximately 0.700 MiB.
- Architecture specification and versioned configuration created.
- Complexity descriptor reproduced without modification.
- Full repository unit-test regression: 148/148 passed.
- All seven phase report checksums verified.
- Previous repository checkpoint and Git status preserved.
- No trained model, new detector benchmark or test prediction produced.

Consolidated architecture configuration SHA-256:

    2a2b242daf74464cd65dda9d802049819a3fb0db713fb1a9ee7de672ce7790d0

The analytical and synthetic reference checks do not replace
actual PyTorch model validation.

See [Model architecture](MODEL_ARCHITECTURE.md).

See [Phase 06 report](phases/06_architecture_design.md).

### Phase 07

- Dedicated sbd-torch environment created.
- Python 3.10.22, NumPy 2.2.6 and PyTorch 2.14.1+cu126.
- Compiled CUDA 12.6 and cuDNN runtime code 91002.
- Native Volta GPU support verified.
- GPU environment validation: SLURM job 36560 on gn01.
- Editable shot_detection package installation completed.
- Spatial encoder actual trainable parameters: 42672.
- Temporal fusion actual trainable parameters: 16512.
- Temporal network actual trainable parameters: 124160.
- Classification head actual trainable parameters: 130.
- Total actual trainable parameters: 183474.
- Feature receptive field: 125 positions.
- Raw-frame receptive field: 126 frames.
- Independent hard-cut and gradual-transition logits implemented.
- Weighted masked BCE-with-logits implemented.
- Masked positions receive no loss gradient.
- Inactive-channel and all-masked loss behavior verified.
- Synthetic CPU component and complete-model integration passed.
- Configuration-backed model construction and integrity controls passed.
- Complete CUDA model validation: SLURM job 36586 on gn01.
- Eight complete-model full/chunked sequence lengths verified.
- Maximum reported absolute error: 1.907e-06.
- Unique real-core reconstruction verified.
- Complete CUDA forward and backward execution passed.
- Virtual input gradients excluded.
- Synthetic backward peak allocated memory: 407.37548828125 MiB.
- Synthetic backward peak reserved memory: 518 MiB.
- No optimizer update performed.
- Full repository unit-test regression: 148/148 passed.
- PyTorch dependency validation passed.
- Environment installer and both GPU Slurm scripts passed syntax checks.
- Historical architecture configuration checksums preserved.
- All eight phase report checksums verified.
- Previous repository checkpoint and Git status preserved.
- No real ClipShots model integration or training performed.
- No final test predictions or detector evaluation results produced.

Complete model GPU validation evidence SHA-256:

    fdeccba7b32f41f9bfe2d28296832c8403c4385dbb4c7618cea41ecf775b7da8

The observed GPU memory values describe a single synthetic
window with backward computation, not a complete training
loop or a definitive resource benchmark.

CPU backward smoke tests on the login node emitted a CUDA
stub-library warning but passed. Actual GPU validation
succeeded on the allocated compute node.

See [Phase 07 report](phases/07_model_implementation.md).

See [GPU validation evidence](evidence/phase07/model_gpu_validation_36586.json).

### Phase 08

- OpenCV 4.12.0.88 integrated into sbd-torch.
- Existing PyTorch and NumPy versions preserved.
- FFmpeg and FFprobe 9.0.2 reused from sbd-ml.
- Slurm job 36669 passed on the V100.
- Five real development videos, 1874 decoded frames.
- Seventeen windows and five batches verified.
- Two real-batch backward passes completed.
- Training peak allocated GPU memory: 1573.284 MiB at batch size four.
- Real-video full/chunked equivalence: maximum error 0.0.
- Model checkpoint restoration: maximum error 0.0.
- Model parameters remained unchanged.
- No optimizer update or official test evaluation.
- Full regression: 148/148 passed.

See [Phase 08 report](phases/08_model_testing.md).

### Phase 09

- AdamW, constant/cosine scheduler support, masked BCE and gradient clipping.
- Deterministic video-grouped epoch plans, atomic checkpoints and resume state.
- 160/160 regression tests passed after adding optional loss weights.
- Smoke jobs 36673 and 36674 confirmed controlled resume after one update.
- Bitwise equivalence to an uninterrupted optimizer run was not measured.

See [Phase 09 report](phases/09_training_pipeline.md).

### Phase 10

- Ten smoke epochs and 20 updates on three training and two validation videos.
- Training loss: 0.285619 (epoch 1) to 0.178509 (epoch 10).
- Fixed-batch control: F1 1.0 for both frame channels after 20 updates;
  final loss 0.000145 after 200 updates.
- Memorization is not evidence of generalization.

See [Phase 10 report](phases/10_smoke_training.md).

### Phase 11

- Pilot v1 and v2: 96 training and 24 validation videos; 582 updates each.
- Pilot v1 final-epoch training throughput: 2481.745 core frames/s.
- Pilot v2 final-epoch training throughput: 2527.250 core frames/s.
- Peak allocated GPU memory: 6286.590 MiB at batch size 16.
- Pilot v1 frame AP: hard cut 0.882827, gradual 0.025579.
- Pilot v2 frame AP: hard cut 0.079058, gradual 0.014252.
- Original positive weights retained; gradual detection remains unresolved.
- No official test inference; subset threshold diagnostics only.

See [Phase 11 report](phases/11_pilot_training.md).

### Phase 12

- Eight full epochs, 81360 optimizer updates, batch size 16, one V100.
- Complete primary validation membership: 364 videos, 2341034 frames.
- 600 event-calibration configurations across epochs 6 and 8.
- Selected epoch 8: hard 0.9, gradual 0.7, merge gap 2.
- Validation F1 hard 0.857668, gradual 0.587747, macro 0.722708,
  typed micro 0.811265; type-agnostic micro 0.832005.
- One-to-one inclusive overlap, not the original official evaluator.
- 170 regression tests and 1620 production/reference cases passed.
- The trained descriptor and checkpoint are pinned; final test excluded.
- Slurm accounting disabled; training/capture timing from local evidence.

See [Phase 12 report](phases/12_full_training.md).

### Phase 13 and Phase 14 preparation

Additional ablations deferred. Three-method calibration completed on the identical validation inventory.

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 | 75.78% | 0.00% | 37.89% | 68.78% | 73.72% |
| B02 | 82.42% | 56.98% | 69.70% | 78.57% | 82.69% |
| M01 | 85.77% | 58.77% | 72.27% | 81.13% | 83.20% |

Frozen settings: B01 35, B02 0.2, M01 epoch 8 / 0.9 / 0.7 / gap 2. No official test access during preparation.

### Phase 14 official test results

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 PySceneDetect | 66.09% | 0.00% | 33.05% | 55.21% | 61.55% |
| B02 TransNetV2 | 68.79% | 63.40% | 66.10% | 67.37% | 72.18% |
| M01 Lightweight SBD | 79.66% | 61.70% | 70.68% | 73.73% | 75.28% |

All 500 videos; five invalid reference intervals excluded, no videos excluded. Author confirmed applicable instructor approval and separately authorized test execution. Frozen settings unchanged; repeated efficiency measurements completed in Phase 15.

### Phase 15 computational efficiency

| Method | Device | Trainable parameters | Median FPS | Min-Max FPS | Typed test F1 |
|---|---|---:|---:|---:|---:|
| B01 PySceneDetect | CPU | 0 | 1,456.11 | 1,453.74-1,457.42 | 55.21% |
| B02 TransNetV2 | V100 | 7,616,258 | 1,846.33 | 1,841.83-1,846.64 | 67.37% |
| M01 Lightweight SBD | V100 | 183,474 | 2,784.97 | 2,776.34-2,787.98 | 73.73% |

12 validation videos, 50,547 frames per repetition, three repetitions. M01 is 1.51x faster than B02 in this deployment and has 41.51x fewer trainable parameters. M01 operational GPU allocator peak is higher; B02 equivalent analytical MAC/FLOP count unavailable. No test tuning or rerun. See [Phase 15 report](phases/15_computational_efficiency_analysis.md).

### Phase 16 error analysis

M01 reduces hard-cut false positives by 60.7% relative to B02 and detects 65.72% of 2-5-frame gradual references versus 31.44% for B02; gradual false positives remain a limitation. Six preselected AI-assisted visual reviews illustrate plausible, not causal, failure modes. No test tuning.

See [Phase 16 report](phases/16_error_analysis.md).

### Phase 17 final validation

195 unit tests and 1,620 reference cases passed; archived official metrics and diagnostic results reproduced. The predetermined validation-video replay has zero maximum probability error, and event coordinates exactly match the archive. No new training or test inference. See [reproducibility instructions](REPRODUCIBILITY.md).

### Phase 18 technical report

The 16-page English A4 manuscript was prepared using AI-assisted drafting,
compiled, visually checked and accepted by the project author on
2026-12-26. The report, editable LaTeX source, reproducible figure data
and integrity manifest are archived. No new experiments or official-test
tuning were performed. See [Phase 18 report](phases/18_technical_report.md)
and [scientific report](../reports/technical_report/lightweight_sbd_technical_report.pdf).

### Phase 19 presentation and demonstration

- 14 English slides, Italian narration, planned duration 14:10 excluding
  the separate approximately two-minute demonstration.
- Presentation visually reviewed in its editable source and author
  supplied a PPTX export; package structure and content checked.
- Offline demo archive independently checked against all Phase 17 hashes.
- 1128 validation frames, silent H.264 playback, 45.12 seconds, 19 hard
  predictions (17 TP, 2 FP) and 12 total FN.
- Technical-question guide, separate speaker notes and demo instructions archived.
- No new experiments; checkpoint, protocol and official results preserved.
- A timed rehearsal on the actual exam machine and the examination are not
  attested. Phase 13 remains deferred.

See [Phase 19 report](phases/19_presentation_and_demonstration.md).

## 5. Development Environment

Development interface:

    VS Code Remote SSH

Login node:

    fesrv.e4.cluster

Current working directory:

    /home/v.bucciero/projects/lightweight-shot-boundary-detection

Shell:

    Bash

Environment manager:

    Micromamba

Scheduler:

    SLURM 23.11.3

Verified development GPU:

    NVIDIA Tesla V100-SXM2-32GB

Phase 05 reused the existing sbd-ml environment
for CPU preprocessing and data-level tests.

Phase 07 created a dedicated framework environment:

    sbd-torch

Framework:

    PyTorch 2.14.1+cu126

Python:

    3.10.22

CUDA execution was verified on the Tesla V100-SXM2-32GB
on gn01 using NVIDIA driver 570.86.10.

The framework environment includes OpenCV 4.12.0.88.
FFmpeg and FFprobe are invoked from the existing sbd-ml
environment using explicit executable paths.

Real-video development integration passed in Phase 08.

## 6. Previous Project Preservation

Previous repository:

    /home/v.bucciero/projects/shot-boundary-detection

Recorded branch:

    master

Recorded checkpoint:

    94c8715ce34d022482e9e1f4ffc0dbf2e96dda90

No intentional modifications to the previous repository
have been made during the new project initialization.

The Step 01.9 preservation check passed.
The Phase 04, Phase 05, Phase 06 and Phase 07 closure preservation checks
reconfirmed the recorded branch, HEAD and clean Git working tree.

Ignored files were not independently integrity-checked.

## 7. Open Limitations

| ID | Limitation | Required resolution |
|---|---|---|
| L001 | SLURM accounting disabled | Independent experiment logging |
| L002 | Generic GPU resource labels | Verify actual allocated hardware |
| L003 | V100 access verified on gn03 and gn01 | Verify additional nodes or hardware when required |
| L004 | H100 hardware not verified | Optional verification |
| L006 | PyTorch CUDA compatibility verified on the tested V100 only | Verify other GPU configurations, precision modes and actual training workloads when required |
| L007 | Personal storage allowance unknown | Before additional large preprocessing caches or storage allocations |
| L008 | Applicable instructor prerequisite confirmed by author | Earlier scoped author decisions retained; author confirmed prerequisite and authorized official test on 2026-12-25 (D099). No separate claim of instructor approval of the report |
| L010 | Supplemental training integration unverified | Positive-only supervision and isolated unweighted loss reference passed; verify combined objective and scheduling |
| L011 | Complete real-data ambiguity-mask and optimizer behavior unverified | Sampled real-batch and masked-loss controls passed; all-masked optimizer skip implemented but not exercised in completed pilots |
| L012 | TensorFlow GPU compatibility verified on tested V100 | Other GPU configurations not established |
| L013 | Architecture v1 selected and evaluated; design contributions not isolated | Additional controlled architecture comparisons deferred (Phase 13) |
| L014 | Common protocol executed on all 500 official videos | Protocol-specific interpretation; not necessarily original published evaluator |
| L015 | Repository license not selected | Before public release |
| L017 | Git remote not configured | Deferred |
| L018 | External baseline license review pending | Before code redistribution |
| L019 | One zero-byte ClipShots source video | Retain documented unavailability or verify a separately recovered replacement |
| L020 | Visual near-duplicate leakage not excluded | Document exact-hash audit scope; investigate perceptual duplicates if required |
| L021 | Reference annotation completeness not guaranteed | Retain weak-label qualification and assess development-only sensitivity |
| L022 | Spatial and temporal component effects not isolated | Frozen v1 trained and evaluated; controlled architectural ablations deferred |
| L023 | Standalone CPU preprocessing pilot limited to nine videos | Completed full training and repeated end-to-end Phase 15 timing; broader loading and utilization profiling deferred |
| L024 | Training worker scheduling not exhaustively assessed | Full-run epoch 8 throughput 2394.15 core frames/s; Phase 15 standalone inference measurements completed |
| L025 | Persistent Phase 05 Slurm wrapper syntax-checked only | Verify actual execution when the procedures are next required |
| L026 | General runtime architecture configuration not implemented | Fixed-v1 checksum-verified model construction passed; version and validate new variants and training settings |
| L027 | Event postprocessing calibrated on validation only | Frozen candidate settings applied unchanged in official test |
| L028 | Resource estimates specific to tested deployments | Full-run peak allocated memory 6286.59 MiB; repeated Phase 15 inference measurements available, broader hardware and energy tests deferred |
| L029 | Gradual transition detection remains weaker than hard cuts | Official test F1 61.70% vs 79.66%; gradual F1 below B02 |
| L030 | Timed oral rehearsal and actual examination not attested | Rehearse with the exported deck and offline demo on the intended presentation device |

## 8. Experimental Status

| Component | Status |
|---|---|
| Custom model | TRAINED, VALIDATION-CALIBRATED AND OFFICIAL-TEST EVALUATED |
| Physical dataset | ACQUIRED AND VERIFIED WITH ONE SOURCE EXCEPTION |
| Training dataset | SPLIT DEFINED; PREPROCESSING IMPLEMENTED AND VALIDATED |
| Validation split | CREATED AND REPRODUCED |
| Test protocol | COMMON EVENT PROTOCOL FROZEN AND EXECUTED |
| PyTorch environment | CREATED AND V100 CUDA VERIFIED |
| TensorFlow environment | SBD-TRANSNET-GPU VALIDATED |
| Training experiments | SMOKE, FIXED-BATCH CONTROL, PILOT V1/V2 AND FULL RUN COMPLETED |
| Ablation experiments | BOUNDED CLASS-WEIGHT PILOT COMPARISON ONLY; ADDITIONAL ABLATIONS DEFERRED |
| New benchmark results | THREE-METHOD OFFICIAL TEST COMPLETE; 500/500 VIDEOS |

Previous benchmark results remain separate from this
project's experimental results.

## 9. Next Actions

The roadmap deliverables are consolidated. Before the examination, the
author should rehearse the presentation within 15 minutes and verify
offline playback on the actual device. Preserve the final Git checkpoint,
the external checkpoint and demo archive, and all recovery artifacts.
No new training or official-test selection is necessary.

## 10. Resume Instructions

When resuming development, consult:

1. docs/STATUS.md
2. docs/PROJECT_CONTEXT.md
3. docs/ROADMAP.md
4. docs/DECISIONS.md
5. The latest completed phase report.

Inspect the actual Git status before modifying files.

For any future activity, define a new documented objective and
check the frozen candidate and experimental protocol before making changes.

Do not restart completed activities without a documented
reason.

Do not modify the previous repository.

Do not initiate heavy workloads on the login node.

Do not assume pending limitations have been resolved.
