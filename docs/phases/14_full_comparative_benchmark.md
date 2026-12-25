# Phase 14 - Full Comparative Benchmark

Status: COMPLETED WITH RESERVATIONS (2026-12-25).

## Common protocol and frozen candidates

All methods used the same 364 development-validation videos, 2341034 frames and
14811 valid reference events; one invalid reference interval was excluded.
We use maximum-cardinality one-to-one inclusive-overlap event matching.
Per-type counts and type-agnostic counts are accumulated across videos;
macro F1 is the arithmetic mean of hard and gradual F1. Shared endpoints
can count as overlap. This is the common project protocol, not a claim
of exact equivalence with the original ClipShots evaluator.

- B01: PySceneDetect ContentDetector, eight candidate thresholds, selected 35;
  upstream MERGE filtering, minimum scene length 15 frames, hard-cut-only mapping.
- B02: original pretrained TransNetV2, ten candidate thresholds, selected 0.2;
  original single-frame predictions-to-scenes conversion, duration-derived type.
  Border behavior is retained from the upstream scene conversion.
- M01: epoch 8, 183474 parameters, hard threshold 0.9, gradual threshold 0.7,
  merge gap 2; 600 joint calibration combinations across epochs 6 and 8.

Selection maximizes typed macro event F1, followed by typed micro F1 and
predefined method-specific tie-breaks. Baselines retain their own input spatial
processing; a common evaluator does not imply identical input preprocessing.

## Validation results (selection data, not held-out test)

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 | 75.78% | 0.00% | 37.89% | 68.78% | 73.72% |
| B02 | 82.42% | 56.98% | 69.70% | 78.57% | 82.69% |
| M01 | 85.77% | 58.77% | 72.27% | 81.13% | 83.20% |

For transparency, default TransNetV2 threshold 0.5 has type-agnostic F1
84.33%, above M01's 83.20%, but macro F1 57.30%, below its own selected
69.70%. PySceneDetect default threshold 27 gives macro F1 36.28% and
type-agnostic F1 72.00%. The default results are retained in the evidence.
No claim of test superiority is justified by these selection results.

## Reproducibility

- B01 full validation job 36828 on CPU; B02 job 36829 on V100.
- Separate TensorFlow 2.15.1 CUDA 12.2/cuDNN 8.9.4 environment, GPU
  validation job 36825; prior environment preserved.
- Calibration grids, timing evidence and selected configuration hashes are
  archived under docs/evidence/phase14. Large score archives and per-video
  replay outputs remain on the cluster and are identified by their hashes.
- Calibration elapsed times include threshold evaluation and are not a
  comparable standalone inference-speed benchmark.
- Frozen settings: configs/evaluation/common_benchmark_v1.json.

## Official test execution (2026-12-25)

The project author confirmed the applicable instructor-approval prerequisite
and authorized the complete test benchmark. This is recorded as an author
confirmation, not independent documentary verification of instructor approval.
Before inference, the common runner passed the three-video, 376-frame
development smoke replay for all methods. The smoke results were integration
checks, not test accuracy estimates. The frozen protocol was not edited.

- Runner checkpoint: e09eb2f6a0579cfc53bde9022cf30337470ade5e.
- B01 Slurm job 37364; B02 job 37365; M01 job 37366; aggregate job 37368.
- All methods: 500/500 official videos, 3,241,806 decoded frames.
- 7,204 valid reference events (4,903 hard, 2,301 gradual); five invalid
  reference intervals excluded by the predeclared geometry rule; no excluded videos.
- No training, checkpoint selection or threshold adjustment on official test
  predictions. Test annotations had previously been inspected for dataset
  integrity/descriptive analysis only (Phase 04); this is not claimed to be a
  wholly unseen annotation collection.
- Common one-to-one inclusive-overlap project evaluator, not necessarily
  identical to the published official ClipShots evaluator.

## Official test event results

| Method | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 | Agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| B01 PySceneDetect | 66.09% | 0.00% | 33.05% | 55.21% | 61.55% |
| B02 TransNetV2 | 68.79% | 63.40% | 66.10% | 67.37% | 72.18% |
| M01 Lightweight SBD | 79.66% | 61.70% | 70.68% | 73.73% | 75.28% |

| Method | Type | Precision | Recall | F1 | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|
| B01 | Hard | 56.95% | 78.73% | 66.09% | 3860 | 2918 | 1043 |
| B01 | Gradual | 0.00% | 0.00% | 0.00% | 0 | 0 | 2301 |
| B01 | All typed | 56.95% | 53.58% | 55.21% | 3860 | 2918 | 3344 |
| B01 | Agnostic | 63.48% | 59.73% | 61.55% | 4303 | 2475 | 2901 |
| B02 | Hard | 55.36% | 90.84% | 68.79% | 4454 | 3592 | 449 |
| B02 | Gradual | 63.00% | 63.80% | 63.40% | 1468 | 862 | 833 |
| B02 | All typed | 57.07% | 82.20% | 67.37% | 5922 | 4454 | 1282 |
| B02 | Agnostic | 61.15% | 88.08% | 72.18% | 6345 | 4031 | 859 |
| M01 | Hard | 74.76% | 85.25% | 79.66% | 4180 | 1411 | 723 |
| M01 | Gradual | 55.48% | 69.49% | 61.70% | 1599 | 1283 | 702 |
| M01 | All typed | 68.20% | 80.22% | 73.73% | 5779 | 2694 | 1425 |
| M01 | Agnostic | 69.64% | 81.91% | 75.28% | 5901 | 2572 | 1303 |

M01 leads B02 by 10.87 percentage points on hard F1, 4.59 on macro F1,
6.35 on typed micro F1 and 3.10 on agnostic micro F1.
B02 leads gradual F1 by 1.70 points; M01 has higher gradual recall but lower
gradual precision. M01 reduces typed false positives from 4454 to 2694 (39.5%),
with a modest reduction in typed recall. B01 is a hard-cut-only method by
its defined event mapping. Results do not isolate component contributions:
the additional architectural ablations were deferred.

## Preliminary operational measurements

| Method | Inference seconds | Frames/s | Python peak RSS MiB | GPU allocator peak MiB |
|---|---:|---:|---:|---:|
| B01 | 2211.75 | 1465.72 | 66.13 | N/A (CPU) |
| B02 | 1682.74 | 1926.50 | 1657.80 | 1266.58 |
| M01 | 1146.86 | 2826.68 | 1402.10 | 1286.01 |

M01 observed throughput is about 1.47x B02 and 1.93x B01. These are
operational observations, not the controlled Phase 15 efficiency results.
They include decoding, inference and selected event conversion, excluding
model loading, file hash checks and evaluation. B01 uses CPU; B02 and
M01 use V100 GPUs on the same node in concurrent jobs. CPU memory is process
peak RSS, not total system memory. GPU allocator peaks are framework-specific,
and M01's observed GPU peak is slightly higher than B02's. No claim of
statistical significance, general hardware speedup or peak memory superiority
is made. Controlled repeat measurements are planned separately.

## Evidence and closure

- [Official aggregate summary](../evidence/phase14/official_test/summary.json)
- [Recorded authorization](../evidence/phase14/official_test/official_test_authorization.json)
- Per-method completion metadata in the same evidence directory.
- Aggregate SHA-256: 58a9ddf60190c196cbd8c1c09ca1c64632d8896cde2a6bdef90fe3aaaf85afad.
- Raw per-video predictions, inventories and scoring results remain in
  logs/evaluation/common_benchmark_v1/official_test and are pinned by the
  checksums in the aggregate summary.
- Phase 14 is complete with reservations: matching-protocol scope, deferred
  ablations, previously documented annotation limitations and provisional
  efficiency measurements. Next: Phase 15 computational efficiency analysis,
  without modifying frozen detector weights, thresholds or test results.
