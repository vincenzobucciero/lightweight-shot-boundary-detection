# Project Status

## 1. Current State

| Field | Value |
|---|---|
| Last update | 2026-12-21 |
| Latest completed phase | 04 - Dataset Analysis |
| Next planned phase | 05 - Data Preprocessing |
| Phase 04 status | COMPLETED WITH RESERVATIONS |
| Instructor approval | PENDING |
| Repository | lightweight-shot-boundary-detection |
| Branch | main |
| Initial commit | 726f609ed2c1985d5f4cbb519204ab712aee9861 |
| Git remote | NOT CONFIGURED |
| Model implementation | NOT STARTED |
| Model training | NOT STARTED |
| Final evaluation | NOT STARTED |

## 2. Phase Progress

| Phase | Activity | Status |
|---|---|---|
| 00 | Cluster Resource Audit | COMPLETED WITH RESERVATIONS |
| 01 | Repository Initialization | COMPLETED |
| 02 | State of the Art | COMPLETED |
| 03 | Dataset Acquisition | COMPLETED WITH RESERVATIONS |
| 04 | Dataset Analysis | COMPLETED WITH RESERVATIONS |
| 05 | Data Preprocessing | PENDING |
| 06 | Architecture Design | PENDING |
| 07 | Model Implementation | PENDING |
| 08 | Model Testing | PENDING |
| 09 | Training Pipeline | PENDING |
| 10 | Smoke Training | PENDING |
| 11 | Pilot Training | PENDING |
| 12 | Full Training | PENDING |
| 13 | Ablation Studies | PENDING |
| 14 | Full Comparative Benchmark | PENDING |
| 15 | Computational Efficiency Analysis | PENDING |
| 16 | Error Analysis | PENDING |
| 17 | Reproducibility and Final Validation | PENDING |
| 18 | Technical Report | PENDING |
| 19 | Presentation and Demonstration | PENDING |

## 3. Current Phase Progress

| Step | Activity | Status |
|---|---|---|
| 04.1 | Annotation schema inspection | COMPLETED |
| 04.2 | Annotated and decoded frame-count consistency | COMPLETED |
| 04.3 | Temporal indexing and official evaluator inspection | COMPLETED WITH RESERVATIONS |
| 04.4 | Annotation interval anomaly analysis | COMPLETED |
| 04.5 | Transition distribution analysis | COMPLETED |
| 04.6 | Gradual transition duration analysis | COMPLETED |
| 04.7 | Nominal class imbalance analysis | COMPLETED |
| 04.8 | Supplemental dataset semantics | COMPLETED WITH RESERVATIONS |
| 04.9 | Exact duplication and content leakage analysis | COMPLETED WITH RESERVATIONS |
| 04.10 | Supervision policy and candidate selection | COMPLETED WITH RESERVATIONS |
| 04.11 | Deterministic stratified train/validation split | COMPLETED |
| 04.12 | Statistical visualization generation | COMPLETED |
| 04.13 | Phase completion report and checksum verification | COMPLETED |
| 04.14 | Reproducibility, preservation and documentation consolidation | COMPLETED WITH RESERVATIONS |

Phase 05 is the next planned phase and has not started.
Instructor approval remains pending. Model development and training
have not started.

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
will be addressed during preprocessing.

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

No new software environment has been created for this
project.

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
The Phase 04 closure check reconfirmed the recorded branch,
HEAD and clean Git working tree.

Ignored files were not independently integrity-checked.

## 7. Open Limitations

| ID | Limitation | Required resolution |
|---|---|---|
| L001 | SLURM accounting disabled | Independent experiment logging |
| L002 | Generic GPU resource labels | Verify actual allocated hardware |
| L003 | GPU model verified only on gn03 | Verify additional nodes when needed |
| L004 | H100 hardware not verified | Optional verification |
| L006 | PyTorch GPU compatibility unverified | Before GPU-dependent development |
| L007 | Personal storage allowance unknown | Before additional large preprocessing caches or storage allocations |
| L008 | Instructor approval pending | Before substantive model development; Phase 03 was explicitly authorized by the project author (D052) |
| L010 | Supplemental partial-supervision implementation pending | Implement and test positive-only label masking before supplemental training |
| L011 | Annotation anomaly masking not implemented | Implement and test target construction and invalid-region masking in Phase 05 |
| L012 | TensorFlow GPU compatibility unverified | Before neural baseline evaluation |
| L013 | Final architecture not selected | Phase 06 |
| L014 | Final experimental protocol not defined | Before final evaluation |
| L015 | Repository license not selected | Before public release |
| L017 | Git remote not configured | Deferred |
| L018 | External baseline license review pending | Before code redistribution |
| L019 | One zero-byte ClipShots source video | Retain documented unavailability or verify a separately recovered replacement |
| L020 | Visual near-duplicate leakage not excluded | Document exact-hash audit scope; investigate perceptual duplicates if required |
| L021 | Reference annotation completeness not guaranteed | Retain weak-label qualification and assess development-only sensitivity |

## 8. Experimental Status

| Component | Status |
|---|---|
| Custom model | NOT IMPLEMENTED |
| Physical dataset | ACQUIRED AND VERIFIED WITH ONE SOURCE EXCEPTION |
| Training dataset | SPLIT DEFINED; PREPROCESSING PENDING |
| Validation split | CREATED AND REPRODUCED |
| Test protocol | NOT FINALIZED |
| PyTorch environment | NOT CREATED |
| TensorFlow environment | NOT CREATED |
| Training experiments | NONE |
| Ablation experiments | NONE |
| New benchmark results | NONE |

Previous benchmark results remain separate from this
project's experimental results.

## 9. Next Actions

1. Confirm instructor approval before substantive model development.
2. Plan Phase 05 - Data Preprocessing using the frozen development split.
3. Define resource-efficient frame processing and storage requirements.
4. Implement and test temporal targets, invalid-region masks and partial supervision.
5. Verify the training environment before GPU-dependent development.
6. Keep the official test set isolated from model selection.

## 10. Resume Instructions

When resuming development, consult:

1. docs/STATUS.md
2. docs/PROJECT_CONTEXT.md
3. docs/ROADMAP.md
4. docs/DECISIONS.md
5. The latest completed phase report.

Inspect the actual Git status before modifying files.

Continue from the first incomplete step of the current
phase.

Do not restart completed activities without a documented
reason.

Do not modify the previous repository.

Do not initiate heavy workloads on the login node.

Do not assume pending limitations have been resolved.
