# Phase 00 — Cluster and Resource Audit

**Project:** Lightweight Spatiotemporal Deep Learning for Video Shot Boundary Detection (working title)  
**Author:** Vincenzo Bucciero  
**Date:** 19 December 2026  
**Status:** Audit complete; implementation approval pending.

## 1. Objective and scope

Assess the feasibility of implementing and training an original lightweight spatial CNN and temporal convolutional model for shot boundary detection, using PySceneDetect and TransNetV2 as baselines. Target the complete ClipShots dataset and official test split. This phase is an inventory and feasibility assessment, not an implementation or training phase. Evidence consists of terminal outputs supplied by the author; the cluster was not independently accessed by the reviewer.

## 2. Session and tools (00.1)

- Login host: `fesrv.e4.cluster`; user: `v.bucciero`; home: `/home/v.bucciero`.
- Rocky Linux 8.10, x86_64, kernel `4.18.0-553.104.1.el8_10.x86_64`, Bash.
- Existing project: `$HOME/projects/shot-boundary-detection`; proposed new project: `$HOME/projects/lightweight-shot-boundary-detection` (not created).
- Git, python3, Micromamba, environment modules, Slurm commands and nvcc available. Python, pip, conda, nvidia-smi, ffmpeg and ffprobe were not found on the initial login PATH; this does not establish system-wide absence.

## 3. Compute resources (00.2–00.3)

Login node: dual AMD EPYC 9124, 32 physical cores, 64 logical CPUs, 251 GiB RAM (232 GiB available at inspection), 15 GiB swap. Heavy computation must use allocated compute nodes.

| Nodes | Configured CPUs per node | Configured RAM per node (MiB) | GPUs per node |
|---|---:|---:|---:|
| gn01–gn04 | 32 | 178000 | 4 |
| gn05 | 56 | 720000 | 2 |
| wn01–wn04 | 32 | 178000 | 0 |
| Total (9 nodes) | 312 total | 2144000 total | 18 total |

GPU nodes total 184 configured CPUs and 1432000 MiB RAM. At inspection gn01, gn02 and gn05 were mixed; gn03 and gn04 idle. GRES `gpu:tesla` is generic and does not establish the model or available GPU count. Slurm 23.11.3. Accounting disabled; association and historical accounting queries unsuccessful. Use independent experiment logging.

| Partition | Nodes | Time limit | Candidate use |
|---|---|---|---|
| debug | all | unlimited as displayed | short smoke checks, subject to policy |
| high-wn / high-gn | wn01 / gn01 | 1 h | short jobs if appropriate |
| norm-wn / norm-gn | wn01–02 / gn01–02 | 12 h | preprocessing / pilot |
| low-wn / low-gn | wn01–04 / gn01–04 | 3 d | preprocessing / training |
| h100gpu | gn05 | 3 d | optional acceleration |
| ulow | all | 14 d | long jobs if appropriate |

Partition metadata showed unrestricted group/account/QOS fields, but does not guarantee authorization or immediate availability. No personal jobs remained after probes.

### GPU probe evidence

Job 36052 on gn03, low-gn, one GPU, two-minute limit: Tesla V100-SXM2-32GB, 32768 MiB VRAM, compute capability 7.0, NVIDIA driver 570.86.10, reported CUDA 12.8, toolkit 12.8.61, CUDA_VISIBLE_DEVICES=0. Snapshot: 39 C, 5 MiB used, 0% utilization. Volta supports FP16 Tensor Cores, not native BF16 or TF32. Job 36053 on h100gpu was queued then failed to allocate because nodes were busy. Actual GPU model, VRAM and driver on gn05 remain unverified. H100 is not a prerequisite.

## 4. Storage (00.4)

| Mount | Type | Total | Available | Usage |
|---|---|---:|---:|---:|
| /home | NFS4 | 77 TiB | 58 TiB | 25% |
| /projects | NFS4 | 281 TiB | 67 TiB | 77% |
| / | XFS | 428 GiB | 335 GiB | 22% |

Home inode availability approximately 1.5 billion (2% used). Personal and group quota commands returned no output: limits remain unknown. No dedicated scratch mount identified on login node; compute-node scratch unverified. Do not store persistent datasets on login-node local temporary storage. Proposed dataset location `$HOME/datasets/clipshots`, independent of Git. Avoid duplicating archives or creating millions of individual frame files without a measured need.

## 5. Software (00.5)

Micromamba/libmamba 2.9.0, root `~/.micromamba`, conda-forge, linux-64, GLIBC 2.28. System Python 3.6.8, GCC 8.5.0, Git 2.43.0. Build tools gcc/g++, make, cmake, curl, wget, tar, unzip available; ninja not on PATH. Modules include CUDA 12.8, GCC 12.1.1, CMake 4.4.3, MPI and numerical libraries. CUDA module adds a stubs directory to LD_LIBRARY_PATH; possible runtime interference must be tested, not assumed.

Existing environments: base, d2fls-replication, dinoslide-replication, landslide-replication, landslide-thesis, sbd-data, sbd-ml, sbd-transnet. Preserve all. Proposed separate environments `sbd-lightweight` (PyTorch, candidate Python 3.11) and `sbd-lightweight-transnet` (TensorFlow). Verify actual CUDA execution and sm_70 support before freezing dependencies; sm_90 support desirable if Hopper becomes available. Record declared and resolved dependencies including pip packages.

## 6. Previous repository (00.6)

Main repository branch master, clean at `94c8715ce34d022482e9e1f4ffc0dbf2e96dda90` (Ignore temporary report archives and backups). Remote alignment not checked. Preserve old repository. Relevant checkpoints: `89b642f` evaluation, `fa886d7` annotation analysis, `25340e7` ground truth, `76921ff` benchmark, `e990dab` results, `cbc07a4` report.

| External repository | Branch | Commit |
|---|---|---|
| ClipShots | master | 8d033e2591c23b00806179676e0a0b7461468281 |
| PySceneDetect | main | c5ce29c73751e77139e838bd9ce9ab66a8e71a23 |
| TransNetV2 | master | 85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed |

ClipShots and PySceneDetect clean; TransNetV2 has untracked inference/__pycache__/ only. License files present; inspect before reuse. Existing environment snapshots are initial rather than final. All three SBD environments report Python 3.10.22; sbd-ml NumPy 2.2.6, OpenCV headless 4.12.0.88, FFmpeg 9.0.2; sbd-transnet NumPy 1.26.4, TensorFlow 2.15.1, Keras 2.15.0, H5Py 3.16.0, FFmpeg 9.0.2. Package inventory filtered, not exhaustive. TensorFlow GPU compatibility untested.

Candidate reuse: annotation parsing, manifests, video validation, one-to-one matching, metrics, baseline wrappers, Slurm scripts and tests, after review and provenance recording. Original contribution: model architecture, sequence dataset, training, validation, inference and postprocessing. Previous 30-video CPU benchmark (610 events; F1 0.5358 PySceneDetect, 0.7987 TransNetV2) is preliminary only; timing scopes differed and cannot support a controlled GPU efficiency comparison.

## 7. Dataset (00.7)

Archive source `$HOME/projects/shot-boundary-detection/data/raw/clipshots/`:

| Part | Bytes |
|---|---:|
| ClipShots-a | 18874368000 |
| ClipShots-b | 18874368000 |
| ClipShots-c | 10555027769 |
| Total | 48303763769 |

Approximately 48.30 GB / 44.99 GiB. Modification timestamps November 2021. Historical job 18194 on wn01 passed concatenated gzip integrity on 10 November 2026 in 8m05s; job 18195 inspected archive paths; job 18196 found all 30 benchmark videos without duplicates. Current integrity and complete archive coverage remain unverified. Independent file signatures for split segments b/c are not meaningful. Existing extracted videos: 30, 154 MiB; processed directory empty. Reuse archive by streaming, without modifying original or creating an intermediate concatenated file. Existing extraction script supports selected test files, duplicate/missing detection and temporary .partial writes; extend safely for all splits.

| Annotation statistic | Train | Only gradual | Test | Total |
|---|---:|---:|---:|---:|
| Videos | 3657 | 1760 | 500 | 5917 |
| Declared frames | 23523366 | 5907246 | 3241806 | 32672418 |
| Hard (end-start=1) | 117456 | 4540 | 4903 | 126899 |
| Gradual (end-start>1) | 31374 | 5839 | 2301 | 39514 |
| Positive-length intervals | 148830 | 10379 | 7204 | 166413 |
| Nonpositive intervals | 98 | 6 | 5 | 109 |
| Potential out-of-bounds | 0 | 5 | 0 | 5 |
| Empty transition lists | 1351 | 758 | 158 | 2267 |

Counts are annotation-derived, not verified decoded frame counts. Out-of-bounds checks assume zero-based indexing provisionally; categories may overlap. No filename overlap between any official splits; content-level duplication not ruled out. No official validation split: derive validation at video level from development data only, with fixed seed and manifest. Candidate 90/10 ratio, not frozen. Only_gradual contains hard annotations too; completeness of negative labels must be investigated before choosing supervision. Preserve original annotations; explicitly handle malformed intervals and retain all test videos where feasible. ClipShots repository MIT license does not automatically grant redistribution rights for source videos.

### Final list consistency check (00.8.5)

All three TXT lists have no terminal newline, explaining wc -l undercount by one. Logical nonempty and unique entries equal JSON entries: 3657, 1760, 500 respectively. Zero duplicates and zero missing entries in either direction for every split. This validates filename metadata, not physical archive coverage.

## 8. Feasibility (00.8)

Development pool: 5417 videos, 29430612 declared frames, 159209 positive-length intervals. V100 is a credible single-GPU development target; actual model memory and speed remain to be measured. FP32 initial smoke tests, FP16 AMP candidate. No mandatory multi-GPU or H100 dependency. Neural inference comparisons should use identical GPU hardware and timing scopes; standard PySceneDetect runs on CPU and its timing must be labeled separately.

Raw RGB uint8 storage for all declared frames: approximately 127 GB at 48x27, 226 GB at 64x36, 508 GB at 96x54, 903 GB at 128x72, 4.92 TB at 224x224. Excludes metadata and compression. At hypothetical 500/1000/2000/5000/10000 frames/s, a development-pool pass takes approximately 16.35/8.18/4.09/1.64/0.82 hours. These are arithmetic scenarios, not measured throughput; overlap, validation, sampling and I/O change actual training cost. Benchmark decoding/caching and pilot training before committing to a full run.

## 9. Decision register

| ID | Decision | Status |
|---|---|---|
| D001–D002 | New independent repository; preserve previous project | Confirmed |
| D003–D004 | Full ClipShots target; GPU training | Confirmed goals, feasibility conditional |
| D005 | Micromamba isolation | Proposed |
| D006 | Markdown record per phase | Confirmed |
| D007–D009 | English technical docs; single GPU; V100 first | Proposed |
| D010–D014 | External dataset; independent logging; separate frameworks; selective reuse; Python 3.11 | Proposed |
| D015 | Preserve previous checkpoint | Confirmed |
| D016–D018 | Pin baseline commits; record resolved dependencies; separate historical results | Proposed |
| D019–D025 | Reuse archives; development-only validation; video-level split; investigate partial labels; include negative test videos; preserve annotations; no video redistribution | Proposed |

## 10. Open risks and gates

- Professor approval pending: no substantive implementation or training before approval under current plan.
- Personal storage quota and cluster usage policy unknown; confirm before full extraction.
- Current archive integrity, complete membership, decoded video quality and frame counts unverified.
- H100 access/model unverified; optional only.
- PyTorch and TensorFlow GPU runtime compatibility untested; CUDA stub path risk.
- Accounting disabled; log job ID, node, GPU, driver, environment, seed, Git SHA, timings, peak memory, losses, metrics, checkpoints and exit status independently.
- Annotation semantics, malformed intervals, class imbalance and potential content duplicates require analysis.
- Architecture, sampling, preprocessing, training budget, evaluation protocol and license choice not frozen. Do not tune on official test data. No guarantee of exceeding TransNetV2.

## 11. Representative audit commands

Read-only inventory: `whoami`, `hostname`, `lscpu`, `free -h`, `sinfo -N`, `scontrol show node`, `scontrol show partition`, `squeue -u "$USER"`, `sacctmgr`, `sacct`, `nvcc --version`, `module list`, `module avail`, `df -hT`, `df -ih`, `quota -s`, `quota -gs`, scoped `ls`, `find`, `du -sh`, `stat`, `file`, `micromamba info`, `micromamba env list`, `micromamba list -n ENV`, `git --no-optional-locks status --short --branch`, `git rev-parse HEAD`, `git log`, `git ls-files`. GPU probe used `srun --partition=low-gn --nodelist=gn03 --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --gres=gpu:tesla:1 --time=00:02:00 --immediate=30` with nvidia-smi and nvcc; second probe used h100gpu without nodelist. Python standard-library checks via `micromamba run -n sbd-data python` read annotation JSON and compared logical TXT entries using splitlines and Counter. Historical integrity command concatenated the three archive parts into `gzip -t`; not rerun in this phase. This is a consolidated command summary, not a verbatim transcript.

## 12. Closure (00.9)

Steps 00.1–00.8 completed with the stated reservations. This Markdown is the phase 00 deliverable, intended for `docs/phases/00_cluster_resource_audit.md` in the future repository. No new repository, environment, dataset extraction, dependency installation or training was performed during the reported audit. No commit or push made. Next phase: initialize the independent repository after authorization, preserve the old checkpoint, and progressively define the scientific protocol. The audit supports conditional technical feasibility, not verified end-to-end execution.
