# Phase 14 - Full Comparative Benchmark

Status: IN PROGRESS (validation-only preparation).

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

## Pending

Implement and validate a test inference/evaluation entrypoint using synthetic
and/or development-only checks; enforce frozen settings and a common test
inventory, preserve per-video results and measure inference resources.
Official test inference requires separate authorization and the applicable
instructor-approval prerequisite. No official test inference or calibration
is performed here. Phase 13 additional ablations are deferred, not completed.
