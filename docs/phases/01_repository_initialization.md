# Phase 01 — Repository Initialization

**Date:** 2026-12-19  
**Project:** Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection  
**Author:** Vincenzo Bucciero  
**Status:** Preparation validated; initial Git checkpoint pending.

## 1. Objective

Establish an independent, reproducible repository for the revised Multimedia project, whose primary contribution is an original neural shot boundary detector. Preserve the previous comparative benchmark and avoid premature model development or expensive computational activities while instructor approval is pending.

## 2. Initial state

The Phase 00 resource audit had established access to a Tesla V100-SXM2-32GB GPU on gn03, identified existing ClipShots archives, and documented unresolved storage, dataset and framework compatibility constraints. No new project environment had been installed. The previous repository was recorded on branch `master` at `94c8715ce34d022482e9e1f4ffc0dbf2e96dda90`.

Development takes place through VS Code Remote SSH on `fesrv.e4.cluster`, using Bash and Git 2.43.0.

## 3. Activities and results

| Step | Activity | Result |
|---|---|---|
| 01.1 | Initialize independent local repository | Completed; branch `main` |
| 01.2 | Create modular directory structure | Completed; 37 subdirectories |
| 01.3 | Configure Git exclusions | Completed; 21 expected classifications matched |
| 01.4 | Create README | Completed |
| 01.5 | Record project context | Completed |
| 01.6 | Define roadmap | Completed; 20 phases |
| 01.7 | Record decisions and status | Completed; 44 unique decisions, 18 limitations |
| 01.8 | Import Phase 00 report | Completed; checksum recorded |
| 01.9 | Validate repository and preservation | Structural and operational checks passed |
| 01.10 | Configure Git identity and create checkpoint | Identity verified; commit pending |
| 01.11 | Prepare phase report | This document; final inclusion pending |

## 4. Repository organization

Repository root: `~/projects/lightweight-shot-boundary-detection`.

The `src/shot_detection/` package separates data, models, training, inference, evaluation and utilities. External baseline integrations are separated under `baselines/`. Configuration, scripts, SLURM jobs, tests, environments, experiments, results, checkpoints, logs, reports and documentation have dedicated directories.

Initially 29 `.gitkeep` files were created. The placeholder in `docs/phases/` was removed after importing the Phase 00 report, leaving 28 placeholders. No placeholder Python implementations were introduced.

Git exclusions cover large datasets, model weights, runtime logs, temporary files, local environments, credentials and generated artifacts. Selected scientific results, configuration files and reproducibility metadata may be tracked after review. Ignore rules are not a substitute for staged-content inspection.

## 5. Documentation

The following measurements were recorded at Step 01.9, before closure edits and addition of this report.

| Document | Lines | Words | Bytes |
|---|---:|---:|---:|
| README.md | 247 | 884 | 7306 |
| docs/DECISIONS.md | 249 | 1256 | 8673 |
| docs/PROJECT_CONTEXT.md | 609 | 2166 | 16118 |
| docs/ROADMAP.md | 756 | 2634 | 19177 |
| docs/STATUS.md | 219 | 1057 | 6522 |
| docs/phases/00_cluster_resource_audit.md | 144 | 1915 | 13535 |
| Total | 2224 | 9912 | 71331 |

The imported Phase 00 report had SHA-256:

`d17616a0ac26bd87932c89fd681372d321d9525c6032337721d14207064b1857`

All required documents were present and nonempty. Heading inventories and counts were checked; these checks do not constitute a complete semantic review of every line.

## 6. Scientific direction and decisions

The candidate architecture combines a lightweight spatial CNN and temporal convolutions. A three-class frame-level formulation is under consideration. Architecture details, training labels, loss functions and evaluation protocol are not finalized.

PySceneDetect and pretrained TransNetV2 remain comparative baselines, not original contributions. GPU execution is targeted for neural training and inference; standard PySceneDetect remains CPU-based. The complete official ClipShots test set is the target, subject to physical availability and a documented annotation validity policy. The official test set must not be used for configuration selection.

The decision register contains D001–D044. Proposed choices remain subject to technical validation. The roadmap prioritizes original implementation and training over optional ablations and infrastructure expansion.

## 7. Validation evidence

At Step 01.9 the repository contained 38 directories including the root, 28 `.gitkeep` files, six Markdown documents and one `.gitignore`, for 35 files excluding `.git`. All 35 files were visible as untracked. No commit or remote existed.

The previous repository was checked using read-only Git queries. Its branch remained `master`, its HEAD matched `94c8715ce34d022482e9e1f4ffc0dbf2e96dda90`, and its working tree was clean. This establishes preservation of the observed Git state, not byte-level integrity of ignored files or remote alignment.

`squeue -u "$USER"` returned only its header. No personal SLURM jobs were listed at the time of validation.

Local Git author and committer identities were subsequently verified and matched. The author name is `vincenzobucciero`. The email is deliberately omitted from this report; Git commit metadata will contain the configured address. No global configuration change was required.

## 8. Representative commands

```bash
git init -b main
git rev-parse --show-toplevel
git status --short --branch --untracked-files=all
find . -path './.git' -prune -o -type f -print
sha256sum README.md docs/*.md docs/phases/*.md
git --no-optional-locks -C "$HOME/projects/shot-boundary-detection" status --short --branch
squeue -u "$USER"
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

## 9. Remaining constraints

- Instructor approval remains pending.
- The repository license and remote are not configured.
- Full physical dataset coverage, current archive integrity and personal storage allowance remain unverified.
- PyTorch and TensorFlow GPU runtime compatibility remain unverified; environment validation must precede GPU-dependent work.
- H100 access and hardware characteristics remain unverified and are not prerequisites for initial development.
- Annotation anomalies and the supervision semantics of `only_gradual` require investigation.
- SLURM accounting is disabled; independent experiment records will be required.

No new dataset extraction, environment installation, model implementation, training or benchmark was performed during Phase 01.

## 10. Closure and next phase

Repository preparation and structural validation are complete. The remaining closure actions are to synchronize project status documents, review the staged files, create the initial local Git checkpoint and verify the resulting working tree. This report does not claim that the commit already exists; Git history will provide that evidence.

The next planned phase is Phase 02 — State of the Art. Substantive development remains subject to instructor approval. The previous project must remain independently accessible and unchanged.
