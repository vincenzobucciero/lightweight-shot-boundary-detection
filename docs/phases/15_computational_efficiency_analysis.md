# Phase 15 - Computational Efficiency Analysis

**Status: COMPLETED WITH RESERVATIONS**
**Date:** 2026-12-25
**Starting checkpoint:** `a90144a46cc18728b1b46c162c36d24eba051962`

## 1. Objective and frozen settings

Quantify computational efficiency without changing the detector weights,
thresholds, preprocessing or event-matching protocol evaluated in Phase 14.
M01 uses the selected epoch-8 checkpoint, hard threshold 0.9, gradual threshold
0.7 and merge gap 2. B01 and B02 retain their frozen validation selections
(35 and 0.2 respectively). No new official test inference or threshold search
was performed in Phase 15.

## 2. Repeated real-video protocol

The predeclared seed-42 selection chose three videos from each of four
frame-count quartiles of the development validation inventory. Selection was
deterministic and independent of accuracy and annotations. Twelve videos,
50,547 frames per repeat, three repetitions (151,641 timed frame visits per
method), one middle-length warm-up video, and a four-position rotation of
filename order per repeat. All methods processed the same sample.
Event-coordinate digests were stable across repeats for each method/video.

B01 used four allocated CPU cores in low-wn. B02 and M01 ran sequentially
as separate processes on the same V100 allocation in low-gn (job 37377);
this does not establish exclusive node use. Method order was not
counterbalanced. File-system and OS cache states were not reset.

The real-video timer covers decoding, resizing, inference/scoring and selected
event conversion; SHA-256 verification, reference scoring, serialization and
model loading are outside the timer. B01 uses direct selected-threshold
ContentDetector processing, with score replay equivalence checked outside
the timed region. B02 uses its original prediction interface; M01 uses
the operational batch-16, 256-position / 131-core window pipeline.
FPS is total frames divided by the summed per-video elapsed times for
each repeat. The median and min-max range summarize those three runs.

## 3. Throughput and comparative accuracy

| Method | Device | Trainable parameters | Median FPS | Min-Max FPS | Typed test F1 |
|---|---|---:|---:|---:|---:|
| B01 PySceneDetect | CPU | 0 | 1,456.11 | 1,453.74-1,457.42 | 55.21% |
| B02 TransNetV2 | V100 | 7,616,258 | 1,846.33 | 1,841.83-1,846.64 | 67.37% |
| M01 Lightweight SBD | V100 | 183,474 | 2,784.97 | 2,776.34-2,787.98 | 73.73% |

Throughput is measured on the development-only sample; F1 is the already
archived official-test typed event micro F1, not accuracy on the timing sample.

| Method | Repeat 1 (s) | Repeat 2 (s) | Repeat 3 (s) |
|---|---:|---:|---:|
| B01 | 34.714 | 34.683 | 34.770 |
| B02 | 27.444 | 27.372 | 27.377 |
| M01 | 18.206 | 18.130 | 18.150 |

M01 reaches 1.508x the end-to-end throughput of B02 and
1.913x that of B01 under these specific deployment conditions.
The latter compares a GPU deployment against CPU execution, not equal hardware.
M01 leads the tested methods in overall typed event F1, but B02 retains a
higher gradual-transition F1 (63.40% compared with M01 61.70%).
The repeated timing result is consistent with the preliminary Phase 14
operational observations, without treating those observations as controlled runs.

![Accuracy and throughput](../evidence/phase15/accuracy_efficiency.png)

## 4. Model complexity and storage

B01 is non-neural, so neural parameter and MAC/FLOP counts are not applicable.
B02 has 7,616,258 trainable parameters and
7,618,050 saved variable elements,
occupying 30,472,200 bytes in variable tensors.
Its SavedModel container occupies 36,455,442 bytes.
M01 contains 183,474 trainable parameters and
733,896 state tensor bytes. The serialized training
checkpoint occupies 2,332,427
bytes including optimizer state and other metadata. Serialized container
sizes are not equivalent measures of weights.

M01 uses 41.51x fewer trainable parameters, a reduction of
97.59% relative to B02.

The pinned convolution/linear analytical estimate for M01 is:

- 893,943,808 MACs per 256-position input window.
- 1,787,887,616 FLOPs per window, counting two FLOPs per MAC.
- 6,823,998.53 MACs per full emitted core frame.
- 13,647,997.07 FLOPs per full emitted core frame.

The 256/131 window-to-core ratio accounts for context overhead; the final
partial core can increase the effective per-frame cost. The analytical
count excludes normalization, pooling, activation, decoding, data transfer
and other non-MAC operations. No equivalent audited B02 MAC/FLOP count is
available; no cross-model FLOP reduction is claimed.

## 5. Synthetic forward measurements

Five warm-up calls and twenty timed calls per configuration, seed 42,
frozen precision settings, preallocated synthetic host pixel arrays,
model calls and synchronized host output (including input conversion and
transfer, but excluding decoding and event conversion). B02 batch 1
uses 100 positions at 27 x 48; M01 uses 256 positions at 36 x 64.
Core FPS is nominal core positions divided by median call latency, not
real-video end-to-end throughput.

| Method | Batch | Input frames/window | Nominal core frames/window | Median latency (ms) | Nominal core FPS | Allocator peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| B02 | 1 | 100 | 50 | 17.211 | 2,905.17 | 182.00 |
| M01 | 1 | 256 | 131 | 5.550 | 23,602.50 | 111.30 |
| M01 | 16 | 256 | 131 | 41.021 | 51,095.75 | 1286.01 |

The lower batch-1 latency of M01 is observed for these different native
window shapes; it must not be interpreted as a same-tensor kernel benchmark.
M01 batch 16 improves nominal throughput but increases batch latency.

## 6. Memory

| Method | Process peak RSS (MiB) | Child peak RSS (MiB) | Operational GPU allocator peak (MiB) |
|---|---:|---:|---:|
| B01 | 78.53 | 78.53 | N/A |
| B02 | 1613.93 | 1613.93 | 196.85 |
| M01 | 1398.70 | 1398.70 | 1286.01 |

Process peak RSS and child peak RSS are separate OS high-water observations,
not their sum or whole-process-tree memory. GPU allocator peaks are
framework-specific and not total GPU device memory. B01 has no GPU allocation.
M01 operational peak reserved CUDA memory was
1404.00 MiB.
The batch-1 M01 allocated peak is lower than B02's batch-1 allocator
measurement, but reserved memory can retain the earlier operational
allocation, and the frameworks measure their allocators differently.
Importantly, M01 has the higher operational allocator peak with its
batch-16 inference pipeline; the parameter reduction does not imply
uniformly lower peak runtime memory.

![Efficiency measurements](../evidence/phase15/efficiency_comparison.png)

## 7. Execution and recovery

- Job 37374: B01 completed successfully and was retained.
- Job 37375: B02 completed timing rounds, but failed during metadata
  collection with KeyError for the weight checksum mapping.
- Dependency job 37376 could not run. The metadata lookup was corrected
  from the outer method mapping to its nested implementation mapping.
- Job 37377: B02 and M01 ran successfully in the same sequential allocation.
- Job 37378: common summary completed. Failed-run measurements are not used.

No detector inference algorithm, frozen configuration or checkpoint was
changed by the metadata correction. All result files and the aggregate
summary were archived and checked against the raw outputs.

## 8. Reproducibility and evidence

- Protocol: `configs/evaluation/efficiency_protocol_v1.json`
- Runner: `scripts/evaluation/measure_efficiency.py`
- SLURM: `slurm/evaluation/efficiency_cpu.sbatch`,
  `efficiency_gpu.sbatch`, `efficiency_summary.sbatch`
- Measurements, sample inventory, timings, model inventories, configuration
  and provenance: [summary.json](../evidence/phase15/summary.json) and
  B01/B02/M01 result files in the same directory.
- Integrity manifest: [execution_provenance.json](../evidence/phase15/execution_provenance.json).
- Summary SHA-256: `353990b656b2c20d0bd38807da5b7559ccfaabe7f328e4477d80dc94488a778d`
- Frozen configuration SHA-256: `941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299`
- Official result SHA-256: `58a9ddf60190c196cbd8c1c09ca1c64632d8896cde2a6bdef90fe3aaaf85afad`
- Regression: 187 unit tests passed; shell script syntax validated.

Raw execution log checksums:

- `logs/efficiency_cpu_37374.log`: `5d0521a017994f357449d8315ccbefeeb1945af636bfaeea04840f2a66fa42e9`
- `logs/efficiency_gpu_37375.log`: `1b09cee50fdb36ece00581bde93b6e5cec8c658286e01ddfa8bc7ff552f14d78`
- `logs/efficiency_gpu_37377.log`: `b716baff8ed7cab68fd470ac42c163ec3581e80f004c16aec44edd7631876b18`
- `logs/efficiency_summary_37378.log`: `fab2c11f3c8cef2b4aafd454a30547f321cf10892e8d58d4eb60671c6642f5ac`

## 9. Reservations and conclusion

Only one small deterministic real-video sample, three repetitions, one
V100 allocation, fixed method order and warm caches were measured. Timing
dispersion is descriptive, not an uncertainty interval or evidence of
statistical significance. Hardware-independent rankings, energy efficiency,
equal-resource CPU/GPU comparisons, equivalent B02 analytical FLOPs and
broader device generalization remain unestablished. Phase 13 ablations
remain deferred. The reported accuracy-speed comparison combines two
different splits and the test result is immutable.

Within this protocol, M01 offers the best measured overall typed F1 and
real-video throughput, with substantially fewer trainable parameters than
the neural baseline. Phase 15 is complete with reservations. Next:
Phase 16 - Error Analysis.
