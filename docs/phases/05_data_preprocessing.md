# Phase 05 — Data Preprocessing

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Execution date:** 2026-12-21  
**Repository:** `lightweight-shot-boundary-detection` (branch `main`)  
**Starting checkpoint:** `f45701428198cf9e02d8f1eed78c95c26cb2827b` — Complete Phase 04 ClipShots dataset analysis and deterministic splitting  
**Status:** Preprocessing implementation, development-wide supervision and window audits, technical geometry inspection, real-video integration, preliminary throughput comparison, configuration consolidation and full unit-test regression completed with reservations. Report import, coordination-document reconciliation, final preservation checks and Git closure remain pending.

## 1. Objective, scope and scientific safeguards

The objective of Phase 05 was to develop an original, reusable and resource-conscious data pipeline for the proposed lightweight shot boundary detector. The phase converts the audited ClipShots source videos and annotation intervals into spatially standardized RGB sequences, frame-level targets, supervision masks, reproducible temporal windows and batches. These are the inputs required by the future model. The intended final comparison remains the custom trained detector versus PySceneDetect and pretrained TransNetV2 on all 500 official test videos.

The author explicitly authorized proceeding with preprocessing while the instructor's response to the revised project proposal remained pending. This is a scoped project-management decision, not evidence that instructor approval was received. Phase 05 did not implement a neural network, train or fine-tune weights, evaluate any detector, or select a final model architecture. The initial resolution, context sizes, supervision and sampling strategies are validated preprocessing candidates, not frozen final experimental hyperparameters.

The official test set was not used for preprocessing parameter selection, target generation, sampling simulations, benchmark membership or training/validation/supplemental batch tests. The only new test-set examination in this phase was a technical metadata compatibility audit, using the existing source and split manifests and FFprobe, without opening test annotations. Phase 04 had already included descriptive inspection of the official test annotations; therefore the collection must not be described as fully unseen at the annotation level. No model-based test result has yet been obtained. Final performance comparison must retain a separate locked evaluation protocol.

No source video or annotation was modified, deleted, transcoded or redistributed. No complete persistent RGB frame cache or dense target cache was created. Exact content duplication, unavailable source data and weak reference supervision remain governed by Phase 04.

## 2. Source snapshot and execution environment (05.1)

### 2.1 Frozen input

Dataset root: `$HOME/datasets/clipshots`.

The Phase 03 canonical physical inventory contains 5,917 annotation identities, of which 5,916 nonempty videos had passed physical SHA-256 verification and strict full video decoding. One zero-byte training member is unavailable. The Phase 04 development manifest retains all 5,917 source identities while selecting or excluding records according to the deduplication and supervision policy.

| Role in development manifest | Source records / active videos | Frames for active role | Intended usage |
| --- | ---: | ---: | --- |
| Training | 3,273 | 21,108,285 | Reference-based supervised learning |
| Validation | 364 | 2,341,034 | Development-only validation |
| Supplemental | 1,752 | 5,871,911 | Separate positive-only partial supervision |
| Official test | 500 | 3,241,806 | Final inference/evaluation only |
| Excluded conflicting annotations | 16 | — | Both copies retained physically, inactive |
| Excluded redundant copies | 11 | — | Redundant identities retained, inactive |
| Excluded unavailable | 1 | — | Zero-byte source record retained |
| **Active total** | **5,889** | **32,563,036** | Includes all 500 official test videos |
| **Development total** | **5,389** | **29,321,230** | Training, validation and supplemental |

The training/validation partition is the Phase 04 seed-42 deterministic stratified split of 3,637 eligible original training videos; the supplemental resource was not merged into validation. All 500 official test identities remain intact.

| Pinned source | SHA-256 |
| --- | --- |
| `manifests/dataset_manifest.jsonl` | `f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00` |
| `manifests/development_split_v1.jsonl` | `1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff` |
| `manifests/development_split_v1_summary.json` | `2c54ddfbf16847c3271df264eb08eeec8bcf7652e9c71e71b13774765d2e6c36` |
| `annotations/train.json` | `5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0` |
| `annotations/only_gradual.json` | `e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53` |

The previous Phase 04 report records the preserved test annotation checksum, but Phase 05 supervision code does not load that file.

### 2.2 Environment

This phase reused the existing `sbd-ml` micromamba environment without installing a deep-learning framework into it.

| Component | Observed version / availability |
| --- | --- |
| Python | 3.10.22 |
| FFmpeg / FFprobe | 9.0.2 |
| NumPy | 2.2.6 |
| OpenCV | 4.12.0 |
| PIL, Matplotlib | Available |
| PyTorch, torchvision, PyAV, SciPy, h5py | Not available in this environment at inspection |
| Cluster scheduler | Slurm 23.11.3 (Phase 00) |
| Preprocessing validation | CPU jobs, primarily `low-wn`; no neural-network GPU benchmark |

CPU decoding and data preparation were deliberately separated from model training and inference. The V100 availability established in Phase 00 does not demonstrate that the future PyTorch/TensorFlow environments can execute GPU workloads. CUDA framework installation and GPU smoke tests remain separate gates. The shared NFS home has sufficient observed free capacity for the extracted source videos, but no personal quota has been established; future storage-intensive choices must not infer unlimited capacity from shared free space.

## 3. Spatial representation and geometry (05.2)

### 3.1 Initial encoded-dimension audit and correction

A training-only audit initially classified encoded image dimensions, without accounting for sample aspect ratio (SAR). Among the 3,273 training videos, 2,651 had square encoded geometry, including 2,526 videos encoded at 128 × 128. Encoded orientation and frame counts were:

| Encoded orientation | Videos | Frames |
| --- | ---: | ---: |
| Landscape | 536 | 10,751,379 |
| Portrait | 86 | 107,860 |
| Square | 2,651 | 10,249,046 |

The initial comparison suggested that a square 48 × 48 canvas would avoid more padding than a 64 × 36 canvas. This apparent advantage was revised after investigating displayed rather than merely encoded dimensions. Many ostensibly square frames carry non-square pixel aspect ratios; ignoring that metadata can distort their intended display geometry.

The complete training geometry audit (Slurm job 36506) recorded encoded dimensions, SAR, declared display aspect ratio (DAR), rotation tags and side data. There were 1,670 videos with declared SAR, accounting for 15,652,250 frames, and 1,603 videos with unspecified SAR, accounting for 5,456,035 frames. In this audit the latter used encoded-dimension fallback. No reported SAR/DAR disagreement exceeded the 1% relative discrepancy criterion.

| Display orientation | Videos | Frames |
| --- | ---: | ---: |
| Landscape | 1,751 | 16,708,561 |
| Portrait | 132 | 145,792 |
| Square | 1,390 | 4,253,932 |
| **Total** | **3,273** | **21,108,285** |

The displayed landscape fraction is approximately 79.16% of training frames. Ratio metadata and fallback geometry are not independently validated against visual ground truth; the decision is based on the audited metadata.

### 3.2 Candidate input sizes

The audit compared four initial resolutions under letterboxing. Frame-weighted canvas utilization is the number of pixels occupied by the resized content, relative to available canvas pixels, weighting each video by its decoded frame count. It measures geometric utilization, not image quality, model accuracy or computational speed.

| Canvas (W × H) | Pixels/frame | Mean utilization per video (%) | Frame-weighted utilization, encoded (%) | Frame-weighted utilization, display-aware (%) | Training RGB uint8 storage (GB) | All active RGB uint8 storage (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 × 27 | 1,296 | 74.279 | 67.484 | 85.124 | 82.069 | 126.605 |
| 64 × 36 | 2,304 | 74.260 | 67.478 | 85.069 | 145.900 | 225.076 |
| 48 × 48 | 2,304 | 78.046 | 85.701 | 69.148 | 145.900 | 225.076 |
| 96 × 54 | 5,184 | 74.271 | 67.480 | 85.066 | 328.276 | 506.420 |

Storage estimates use decimal GB and one three-channel uint8 image per original frame, without container, indexing, compression or filesystem overhead. They do not refer to an allocated cache.

The 64 × 36 candidate is retained from the preliminary architecture study. The display-aware audit supports this aspect ratio: it provides approximately 85.07% frame-weighted occupancy versus 69.15% for the equal-pixel-count square canvas. A smaller 48 × 27 candidate has similar occupancy but fewer pixels; a 96 × 54 candidate provides more spatial detail at greater cost. Neither occupancy nor the current timing pilot establishes the best accuracy/resource trade-off. The three alternatives remain candidates for controlled ablation on development data.

For 64 × 36, the median per-video occupancy is 75%. The frame-weighted declared-SAR subgroup occupancy is 93.142%, whereas the encoded-fallback subgroup occupancy is 61.909%. Thus, padding varies with the source geometry even though every processed frame has the same output dimensions.

### 3.3 Implemented transformation

Module: `src/shot_detection/data/spatial.py`. Configuration: `configs/dataset/clipshots_preprocessing_v1.json`.

- Three-channel RGB in HWC order, stored as uint8, not OpenCV's native BGR ordering.
- Resolve display geometry using valid SAR first, then declared DAR, then encoded width/height.
- Flag unacceptable SAR/DAR disagreement rather than silently claiming that contradictory metadata is correct.
- Compute centered aspect-preserving letterboxing to an initial 64-pixel width and 36-pixel height, with black padding (value 0).
- Use OpenCV INTER_AREA for shrinkage and INTER_LINEAR for enlargement.
- Retain RGB uint8 through the decoder, buffers and CPU batch interface. A float32 normalization function producing values in [0,1] was implemented and tested; actual model training will convert the batch and normalize at the framework/device integration stage.
- Preserve original frame presentation order; no temporal subsampling or forced constant-FPS resampling.

Synthetic tests (16/16) covered valid and unavailable ratios, SAR/DAR priority and disagreement, anamorphic footage, portrait and square shapes, odd padding, data type, shape, normalization and RGB channel order.

### 3.4 Real-frame spatial smoke test

| Training video | Encoded/display characteristic | Frame index | Resized content (W × H) | Canvas |
| --- | --- | ---: | --- | --- |
| `-2e4jusnpgk.mp4` | Square, encoded fallback | 1 | 36 × 36 | 64 × 36 |
| `-0pTHLRxvpE.mp4` | 128 × 128 encoded, declared 427:240 display ratio | 0 | 64 × 36 | 64 × 36 |
| `-0OW4NT2_rI.mp4` | Native landscape, 4:3 display | 1 | 48 × 36 | 64 × 36 |
| `-0KxFgJz4~PAOt91Mop9FQ__.mp4` | Portrait, encoded fallback | 1 | 20 × 36 | 64 × 36 |
| `-X1RuFAxTe8BsQ4uem950x8aAkxOwKIM.mp4` | Square, declared SAR | 1 | 36 × 36 | 64 × 36 |

All five real-frame checks passed. The audit produced `audit/spatial_smoke_v1.json` and `audit/figures/phase05/spatial_smoke_v1.png`. The latter was generated but independent visual inspection of its content has not been reported.

## 4. Temporal target convention and supervision (05.3–05.6)

### 4.1 Distinguish source events from target positions

For N decoded frames indexed from 0 to N−1, the Phase 04 event geometry is retained:

```text
Valid event: 0 <= begin < end < N
Hard cut:    end - begin == 1
Gradual:     end - begin > 1
```

Source event endpoints are closed. The neural target represents the inter-frame arrival positions:

- hard cut [b,e] with e=b+1: mark channel hard_cut on frame e;
- gradual [b,e] with e>b+1: mark channel gradual_transition on every frame b+1 through e, inclusive;
- example [0,1] marks hard_cut on frame 1; [10,14] marks gradual_transition on frames 11–14.

Targets are two independent binary channels in an N × 2 uint8 array. A corresponding N × 2 boolean supervision mask determines which positions may contribute to the future loss. This avoids forcing a three-class mutually exclusive decision for unobserved or partial labels; the neural output and loss architecture must be specified later.

Integral floating-point annotation frame counts are accepted; nonintegral counts or malformed interval endpoints are rejected. Valid intervals must be sorted and must not overlap. Touching event endpoints are compatible with disjoint arrival-frame coverage.

### 4.2 Ambiguity and masking

The first frame cannot represent an arrival transition from an observed preceding frame, so both channel masks at index zero are false.

Invalid geometry is not silently repaired or treated as a valid event. The ambiguous masking region extends from the lower endpoint to one position after the higher endpoint, inclusive, clipped to valid video bounds:

```text
lo = max(0, min(begin, end))
hi = min(N-1, max(begin, end)+1)
```

If the clipped region is empty, no in-range mask positions are affected. The mask takes precedence over supervision even when a nominal positive target intersects the ambiguous region. Nominal labels can remain available for diagnostics, while the mask prevents using them as supervised positives.

Training and validation use reference-based supervision: unmarked, unmasked positions are reference negatives, not independently verified negative ground truth. The official only_gradual collection includes hard annotations and incompletely annotated content. Supplemental supervision is therefore positive-only, separately for both channels. Unmarked positions do not become negatives; videos with no valid positive targets supply no direct supervised loss. The test role is rejected by development target generation.

Implementation: `src/shot_detection/data/targets.py` and `configs/dataset/clipshots_targets_v1.json`. All 19 target-generation tests passed, including first-frame exclusion, reversed/zero-length/out-of-range regions, overlapping intervals, dtype and shapes, positive-only mode and mask precedence.

### 4.3 Development-wide effective supervision audit

The full target audit processed all 5,389 development videos, including 756 supplemental videos with no effective supervision. It verified that supervised positives, supervised negatives and masked positions reconcile per channel and that no test annotation file was loaded. Dense target arrays were not persisted.

| Statistic | Training | Validation | Supplemental |
| --- | ---: | ---: | ---: |
| Videos | 3,273 | 364 | 1,752 |
| Decoded frames | 21,108,285 | 2,341,034 | 5,871,911 |
| Valid events | 132,876 | 14,811 | 10,323 |
| Invalid events | 97 | 1 | 11 |
| Ambiguous in-range frames | 2,013 | 2 | 12 |
| Videos with invalid events | 58 | 1 | 8 |
| Videos without effective positives | 1,212 | 134 | 756 |
| Videos with no supervision | 0 | 0 | 756 |

These counts describe the active, deduplicated development roles, not the original official raw annotation totals. The five invalid test annotations identified in Phase 04 are not included in this audit.

| Role / channel | Nominal positives | Supervised positives | Supervised negatives | Masked positions | Masked positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training hard | 104,317 | 104,250 | 20,998,749 | 5,286 | 67 |
| Training gradual | 366,529 | 366,415 | 20,736,584 | 5,286 | 114 |
| Validation hard | 12,186 | 12,186 | 2,328,482 | 366 | 0 |
| Validation gradual | 35,728 | 35,728 | 2,304,940 | 366 | 0 |
| Supplemental hard | 4,519 | 4,519 | 0 | 5,867,392 | 0 |
| Supplemental gradual | 108,675 | 108,675 | 0 | 5,763,236 | 0 |

For example, the hard-cut training mask counts satisfy 104,250 + 20,998,749 + 5,286 = 21,108,285. The masks act independently per channel, and the same frame can be masked in both channels.

| Role / channel | Positive share among supervised positions (%) | Reference negatives per positive |
| --- | ---: | ---: |
| Training hard | 0.494006 | 201.427 |
| Training gradual | 1.736317 | 56.593 |
| Validation hard | 0.520621 | 191.078 |
| Validation gradual | 1.526402 | 64.514 |
| Supplemental hard | 100 | Not applicable |
| Supplemental gradual | 100 | Not applicable |

The 100% supplemental supervision-positive share is a mask-policy consequence; it does not mean every frame contains a transition. The audit reports its negative-to-positive ratio as null because no negative supervision is supplied. Loss weighting, possible focal-loss parameters and supplemental weighting must be selected through the training/validation protocol, not inferred from test statistics. No loss has been executed.

## 5. Temporal sequence construction (05.7)

### 5.1 Window design

Implementation: `src/shot_detection/data/temporal.py`. Configuration: `configs/dataset/clipshots_windows_v1.json`.

The initial analysis of the proposed noncausal temporal convolution and explicit embedding-difference inputs motivates a fixed 256-position input window:

| Parameter | Value |
| --- | ---: |
| Input window T | 256 |
| Left context | 63 |
| Core size | 131 |
| Right context | 62 |
| Virtual/padded frame index | -1 |

The left/right asymmetry reserves an additional left position for a preceding-frame difference in the architecture candidate. Actual network receptive field and border handling have not yet been implemented or verified.

Each core begins at a multiple of 131 and ends at the earlier of the next core boundary or the video frame count. Cores are half-open intervals in global decoded-frame coordinates, partitioning a video without overlap. Context frames may be read repeatedly across windows, but no context or virtual position contributes to supervised loss. The final partial core is preserved. Virtual positions are padded with black RGB data, carry frame index −1 and are excluded by the input/core masks.

For core start c, the logical window spans [c−63,c−63+256). The real read interval is the intersection with [0,N). Padding counts are derived from the truncated logical interval. Labels are indexed in the same global frame coordinate system; supervision is restricted to the valid core.

All 17 temporal tests passed, including short videos, first/interior/final windows, global reconstruction, unique frame coverage, padding, context and supplemental-masking preservation.

### 5.2 Complete development window index

The audit generated the reproducible `manifests/development_window_index_v1.jsonl` (approximately 63 MB) and its summary. The index represents all temporal cores, including those without usable supervision. It stores source split, filename, role, frame count, core/read endpoints, left/right padding, window category and effective positive/negative counts for both channels.

| Statistic | Training | Validation | Supplemental |
| --- | ---: | ---: | ---: |
| Videos | 3,273 | 364 | 1,752 |
| Indexed windows | 162,725 | 18,049 | 45,688 |
| Core frames | 21,108,285 | 2,341,034 | 5,871,911 |
| Fixed input positions | 41,657,600 | 4,620,544 | 11,696,128 |
| Real input positions | 40,993,970 | 4,546,306 | 11,338,190 |
| Virtual input positions | 663,630 | 74,238 | 357,938 |
| Partial final cores | 3,249 | 361 | 1,744 |
| Real-input/core ratio | 1.94208 | 1.94201 | 1.93092 |

A total of 226,462 windows partition the 29,321,230 development frames exactly once by core membership. Effective supervision counts from Section 4 were reproduced for every video; no loss supervision was assigned to context or virtual positions.

The real-input/core ratio quantifies duplicated real frame positions if windows were processed independently. It is not a measured random-seek decoding multiplier; independent window extraction could also incur seek, keyframe and process startup overhead.

| Window category | Training | Validation | Supplemental |
| --- | ---: | ---: | ---: |
| reference_negative_only | 86,874 | 9,827 | 0 |
| hard_only | 54,026 | 6,089 | 2,593 |
| gradual_only | 16,117 | 1,390 | 4,125 |
| both | 5,700 | 743 | 640 |
| no_supervision | 8 | 0 | 38,330 |
| **Indexed total** | **162,725** | **18,049** | **45,688** |

## 6. Deterministic sampling strategies (05.8)

Implementation: `src/shot_detection/data/sampling.py`. Configuration: `configs/dataset/clipshots_sampling_v1.json`.

The primary training candidate is exhaustive membership selection. It preserves all training windows containing usable supervision, excludes the eight no-supervision training cores, and returns windows grouped by source video for efficient sequential decoding. Validation preserves its entire inventory. Supplemental membership is handled separately, with the 38,330 no-supervision windows excluded.

| Role | Eligible video records | Videos contributing eligible windows | Eligible windows |
| --- | ---: | ---: | ---: |
| Training | 3,273 | 3,273 | 162,717 |
| Validation | 364 | 364 | 18,049 |
| Supplemental | 1,752 | 996 | 7,358 |
| **Total** | **5,389** | **4,633** | **188,124** |

An optional stratified_subset training mode was implemented to investigate imbalance-aware subset membership without replacement. It uses four named category pools, largest-remainder integer quota allocation, deterministic seed-ranked SHA-256 membership and cyclic offsets across epochs. Category quotas exceeding available unique members are rejected. Validation and supplemental do not allow this stratified subset mode.

| Category | Available training windows | Pilot weight (%) | Pilot quota for 30,000 windows | Epochs to cover pool |
| --- | ---: | ---: | ---: | ---: |
| reference_negative_only | 86,874 | 40 | 12,000 | 8 |
| hard_only | 54,026 | 30 | 9,000 | 7 |
| gradual_only | 16,117 | 20 | 6,000 | 3 |
| both | 5,700 | 10 | 3,000 | 2 |

The 30,000-window budget and category weights are a simulation, not an adopted final training budget. The configuration retains an unspecified epoch budget. The sampler returns unique identities grouped by video; model-batch randomization and worker scheduling are distinct future concerns.

| Simulated epoch | Unique windows selected in epoch | New windows cumulatively added | Cumulative unique windows | Coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 30,000 | 30,000 | 30,000 | 18.44 |
| 2 | 30,000 | 29,700 | 59,700 | 36.69 |
| 3 | 30,000 | 25,117 | 84,817 | 52.13 |
| 4 | 30,000 | 21,000 | 105,817 | 65.03 |
| 5 | 30,000 | 21,000 | 126,817 | 77.94 |
| 6 | 30,000 | 21,000 | 147,817 | 90.84 |
| 7 | 30,000 | 12,026 | 159,843 | 98.23 |
| 8 | 30,000 | 2,874 | 162,717 | 100.00 |

Adjacent epochs overlap by 300 windows from epoch 2 onward because the small both pool wraps. This is intentional across epochs; no duplicates occur within a selected epoch. The simulated unique-video counts ranged from 2,783 to 2,835. The eight-epoch coverage result demonstrates membership behavior only, not the effectiveness of model learning or class weighting.

All 14 sampling tests passed. Determinism under input reordering, exact quotas, rejection of duplicate identities, no within-epoch replacement, coverage rotation and separate validation/supplemental behavior were verified.

## 7. Decoder, buffering and single-video pipeline (05.9)

### 7.1 Sequential frame decoder

Implementation: `src/shot_detection/data/video.py`.

The decoder probes the selected video stream and invokes FFmpeg to emit binary P6 PPM RGB24 images through an image2pipe stream. Per-frame headers are checked for valid magic, expected geometry, supported bit depth and complete payload. This design offers explicit per-frame dimensions rather than assuming a headerless stream can never change geometry.

The FFmpeg command preserves presentation frame order and avoids implicit constant-frame-rate conversion (`-fps_mode passthrough`). Automatic rotation is disabled; nonzero rotation metadata and display matrices are rejected rather than handled incorrectly. Explicit stream mapping, a strict error policy, bounded decoder threading and expected-count validation are used. Standard error is collected separately. Full validation requires natural exhaustion of the iterator, exact expected count and successful process termination. Early closure releases the process but is not a successful full-stream validation.

Thirteen parser/geometry tests passed.

### 7.2 Synthetic variable-frame-rate verification

The decoder integration used an eight-frame lossless synthetic FFV1 variable-frame-rate video with reported timestamps:

```
0.0, 0.1, 0.4, 0.9, 1.6, 2.5, 3.6, 4.9 seconds
```

The decoded RGB content, frame count and ordering matched the original synthetic frames. Spatial transformation was integrated. Supplying incorrect expected counts of seven and nine resulted in explicit excess/incomplete count failures. Early decoder closure succeeded.

This checks preservation of frames for a VFR fixture rather than claiming that a constant time increment represents all real videos.

### 7.3 Full real-video decode comparison (job 36514)

Five training videos from the spatial smoke procedure were completely decoded; native RGB SHA-256 digests matched an independent raw FFmpeg output invocation for each video. Both references use the same FFmpeg backend, so this is a consistency check, not an independent decoder implementation benchmark.

| Video | Decoded frames | Decode + resize/hash seconds | Observed FPS |
| --- | ---: | ---: | ---: |
| `-2e4jusnpgk.mp4` | 4,111 | 1.207 | 3,407.25 |
| `-0pTHLRxvpE.mp4` | 5,100 | 1.550 | 3,291.04 |
| `-0OW4NT2_rI.mp4` | 7,343 | 7.866 | 933.54 |
| `-0KxFgJz4~PAOt91Mop9FQ__.mp4` | 154 | 0.796 | 193.58 |
| `-X1RuFAxTe8BsQ4uem950x8aAkxOwKIM.mp4` | 1,286 | 0.449 | 2,866.17 |
| **Total** | **17,994** | | |

These timing observations were collected during correctness validation, not a controlled throughput benchmark, and must not be compared directly with later detector runtimes.

### 7.4 Bounded frame buffer

Implementation: `src/shot_detection/data/buffer.py`.

A sequential iterator groups selected windows by video. Overlapping real frame positions between adjacent windows are reused from a bounded cache; stale entries are discarded as the decoder advances. Output arrays are freshly constructed with virtual padding, preventing mutation of one emitted sample from altering cached frames or subsequent windows.

Instrumentation records decoded frames, unique buffered frames, reused frame positions, skipped and drained frames, emitted windows, maximum buffered frames and whether the full stream was validated.

Sparse membership does not automatically imply a random-access decoder. Sequential decoding may still consume intervening frames even when they are not retained for a selected input window. Full-validation mode drains unused suffix frames and verifies exhaustion; prefix-only mode terminates after the last requested read interval and explicitly does not certify the full video. Empty selection is supported. Fourteen buffer tests passed, including bounds, reuse, mutation isolation, strict order, sparse behavior and truncation/excess rejection.

### 7.5 Unified single-video pipeline

Implementation: `src/shot_detection/data/pipeline.py`.

The generator combines target creation, optional geometry probing, sequential decode/resize, buffered window emission and target extraction. Its VideoWindowSample contains:

| Field | Shape | Dtype / meaning |
| --- | --- | --- |
| frames | T × H × W × 3 | uint8 RGB |
| targets | T × 2 | uint8 binary channels |
| supervision_mask | T × 2 | bool, masked loss eligibility |
| input_mask | T | bool, real versus virtual inputs |
| core_mask | T | bool, real core positions |
| frame_indices | T | int64, global index or −1 |
| window | structured metadata | source-frame and context geometry |

The caller must group window identities by video. The pipeline checks frame count and window specification consistency and closes the buffer/decoder on early termination. All seven pipeline unit tests passed.

### 7.6 Real full/sparse integration (job 36515)

The five full videos below were processed through the unified pipeline. Reconstruction using only successive core RGB positions produced SHA-256 values identical to the separate preprocessed reference streams, and each window's geometry and supervision counts matched the pinned index and target audit.

| Video | Core frames | Windows | Frame positions reused from buffer | Maximum buffered frames | Full-stream validation |
| --- | ---: | ---: | ---: | ---: | --- |
| `-2e4jusnpgk.mp4` | 4,111 | 32 | 3,863 | 256 | PASS |
| `-0pTHLRxvpE.mp4` | 5,100 | 39 | 4,750 | 256 | PASS |
| `-0OW4NT2_rI.mp4` | 7,343 | 57 | 6,945 | 256 | PASS |
| `-0KxFgJz4~PAOt91Mop9FQ__.mp4` | 154 | 2 | 86 | 154 | PASS |
| `-X1RuFAxTe8BsQ4uem950x8aAkxOwKIM.mp4` | 1,286 | 10 | 1,125 | 256 | PASS |
| **Total** | **17,994** | **140** | | **≤256** | **PASS** |

No frames were skipped or drained in these exhaustive cases. Each decoded frame was buffered once; overlapping positions were reused without another decode. The same first video was then replayed for two sparse windows. The replay matched the exhaustive sample bytes for RGB, targets, masks and indices. Prefix replay decoded 2,289 frames, retained 449 unique frames, skipped 1,840, emitted two windows and never buffered more than 256 frames. Full-stream validation was correctly reported false.

### 7.7 Extended geometry compatibility (job 36518)

The existing display geometry audit was extended with an explicit role selector, preserving the original default training behavior and output filename. The remaining 2,616 active videos were inspected technically using the frozen manifests, not annotations.

| Role | Metadata records verified | Rotation tags present | Rotation side-data entries | Side-data types reported |
| --- | ---: | ---: | ---: | ---: |
| Training (prior geometry audit) | 3,273 | 0 | 0 | None reported |
| Supplemental + test + validation | 2,616 | 0 | 0 | None reported |
| **Total** | **5,889** | **0** | **0** | **None reported** |

The additional audit covered 1,752 supplemental, 500 test and 364 validation videos; 1,280 reported unspecified SAR and 458 reported SAR 1:1, with other declared ratios among the remainder. No rotational/display-matrix handling extension was required for the inspected active set. This establishes metadata compatibility with the current rejection policy, not full preprocessing execution or per-frame geometry validation for every active video. The SAR/DAR disagreement statistics used for spatial candidate selection remain training-only.

## 8. Storage and controlled preliminary throughput benchmark (05.10)

### 8.1 Method

A complete uncompressed uint8 RGB cache for the active collection at 64 × 36 would contain approximately 225.076 GB of image data. Even training alone would contain approximately 145.900 GB. This motivates investigating a streaming approach instead of allocating a dataset-wide frame cache.

The pilot compares:

- **Bounded streaming:** existing unified sequential video pipeline and frame cache capped at 256 processed frames.
- **Per-video RAM cache:** decode/resize the same video once into a uint8 array containing all its frames, then construct the same temporal windows using direct indexing. Cache only the current video, not the dataset and not multiple epochs.

Both strategies use the same FFmpeg/spatial and target-generation functions, the same core/window geometry and the same full output signature (RGB, targets, masks and frame indices). All videos are fully decoded and all core windows are emitted in each pilot run.

The sample was selected entirely from the training role with seed 42. Nine strata were defined by encoded pixel area (small: ≤128×128; medium: >128×128 and ≤640×360; large: above 640×360) and frame count (short: ≤1,024; medium: 1,025–4,096; long: 4,097–12,000). Candidates above 12,000 frames were excluded for the pilot, not from training. One seed-ranked video per nonempty stratum was chosen.

| Stratum | Eligible pilot candidates | Selected filename | Encoded W × H | Frames |
| --- | ---: | --- | --- | ---: |
| large_long | 8 | `s3Yq9mcHRuXVbsUYhHfUpg__.mp4` | 852 × 480 | 8,306 |
| large_medium | 48 | `vHIZKY42UM17Ile6fPwR8Q__.mp4` | 852 × 480 | 2,400 |
| large_short | 65 | `xon61yztScJ4VgOlRcS4Qg__.mp4` | 480 × 852 | 311 |
| medium_long | 265 | `92ZQg9_5ZKQ.mp4` | 320 × 240 | 7,328 |
| medium_medium | 152 | `2639520909.mp4` | 508 × 288 | 1,706 |
| medium_short | 112 | `vKnOIbciooxEO2ciOer57w__.mp4` | 480 × 480 | 222 |
| small_long | 1,012 | `Cp5NqQ4Y-OM.mp4` | 128 × 128 | 6,911 |
| small_medium | 937 | `mU2yYBrbY857EmFOg6mr8w__.mp4` | 128 × 128 | 3,072 |
| small_short | 505 | `swMTXEw7UQYERvZc1~DFNw__.mp4` | 128 × 128 | 710 |
| **Total selected** | | **9 videos** | | **30,966** |

Each strategy was executed twice in isolated Python processes on the same Slurm job (36520), with two allocated CPUs and 4 GB requested RAM. The order was streaming/cache and cache/streaming. OpenCV and numerical-library threading were constrained. The timer includes per-video probing, target generation, decode/resize, window construction and output hashing, excludes process installation/startup and annotation-file loading outside the timed loop, and sums the per-video elapsed times. Python-process peak RSS was recorded in each fresh worker. Child-process resource-usage values were also recorded, but they are not a clean measurement of isolated FFmpeg-only memory or aggregate simultaneous process memory, and are not used in the decision.

### 8.2 Observed results

Each run processed 9 videos, 30,966 core frames and 241 windows. All four runs had identical per-video output signatures and membership.

| Run | Strategy | Elapsed (s) | Core FPS | Python peak RSS (MiB) | Child peak RSS statistic (MiB) | Retained frame payload (bytes, max) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Streaming | 31.587225 | 980.333 | 86.145 | 85.230 | 1,769,472 |
| 1 | RAM cache | 31.333232 | 988.280 | 135.891 | 135.891 | 57,411,072 |
| 2 | RAM cache | 31.640784 | 978.674 | 135.863 | 135.863 | 57,411,072 |
| 2 | Streaming | 31.626494 | 979.116 | 86.145 | 84.855 | 1,769,472 |

| Comparison | Bounded streaming | Per-video RAM cache |
| --- | ---: | ---: |
| Median elapsed (s) | 31.606859 | 31.487008 |
| Median core frames/s | 979.724423 | 983.476695 |
| Max Python peak RSS (MiB) | 86.144531 | 135.890625 |
| Max retained frame payload (bytes) | 1,769,472 | 57,411,072 |
| Max retained frame payload (MiB) | 1.6875 | 54.751465 |
| Output equivalence | PASS | PASS |

Frame-payload accounting excludes NumPy/Python overhead, decoder memory, targets, output windows, collation, prefetched batches and model memory. At 64 × 36 RGB uint8, each frame occupies 6,912 payload bytes. The buffer payload cap of 256 × 6,912 = 1,769,472 bytes is independent of video length for the current spec. The largest pilot video contains 8,306 frames, so the complete single-video cache is 8,306 × 6,912 = 57,411,072 bytes.

The cache median throughput is only approximately 0.38% greater. The bounded-streaming method uses approximately 32.4 times less maximum retained frame payload, and its observed maximum Python peak RSS is about 36.6% lower. With only two repetitions, filesystem warming and a deliberately stratified small sample, the timing difference is not scientifically sufficient to claim superiority in speed. The memory difference and identical outputs justify adopting bounded streaming as the initial principal data path.

The benchmark does not measure persistent caches reused across epochs, random-seek alternatives, parallel DataLoader workers, GPU utilization, actual training throughput or inference runtime. The sample is not a representative frame-weighted estimate of a whole training epoch. Streaming may require repeated full video decodes over epochs and prefix decoding can read skipped frames; concurrency and data-feed efficiency require future measurement. No permanent frame-cache allocation is approved by these results.

## 9. Multi-video dataset and batch interface (05.11)

### 9.1 Dataset orchestration

Implementation: `src/shot_detection/data/dataset.py`.

ClipShotsWindowDataset provides an iterable NumPy data interface, deliberately not yet a PyTorch Dataset wrapper. Initialization checks the checksum of the complete split manifest and window index, retains the requested development role, and loads only its checksum-pinned annotation source. Role, source split, supervision, filename, relative path, positive integral frame count, annotation alignment and canonical core/read/padding properties are validated. Selected windows are grouped by video using the deterministic sampler.

During iteration the resolved video path must remain inside the dataset root, the file must exist, and selected samples must match the expected window identity and effective supervision counts. Missing/extra samples and mismatched geometry or labels fail explicitly. The source video SHA-256 is not recomputed on every epoch; Phase 03 physical verification and the pinned inventory are the provenance basis. Window metadata and annotations are held in memory; the bounded frame-buffer guarantee is not a guarantee of total process memory independent of index size or video length.

Training, validation and supplemental are independent dataset roles; test annotation loading and test role are rejected by this interface. The full-stream validation flag defaults to true. A prefix-only option is permitted only for stratified training subsets, and does not certify the full source video. The iterable returns samples with source split, filename, role and core start as a stable identity. The interface does not shuffle training batches or implement multi-worker sharding; those tasks must avoid duplicate samples when introduced.

Twelve dataset unit tests passed, including role restrictions, training and supplemental selection, malformed paths, corrupted manifest checksum, inconsistent geometry, incomplete iteration, incorrect supervision counts and grouped multi-video emission. The checksum rejection test was strengthened to change whitespace while retaining valid JSON, forcing the failure to come from the digest mismatch rather than malformed syntax.

### 9.2 Batch collation

Implementation: `src/shot_detection/data/collate.py`.

The collator constructs contiguous arrays by stacking fixed-size windows and transposing RGB input to BTCHW. Labels and masks retain alignment, and sample identities are preserved.

| Field | Batch shape under current candidate | Dtype |
| --- | --- | --- |
| frames | B × 256 × 3 × 36 × 64 | uint8 |
| targets | B × 256 × 2 | uint8 |
| supervision_mask | B × 256 × 2 | bool |
| input_mask | B × 256 | bool |
| core_mask | B × 256 | bool |
| frame_indices | B × 256 | int64 |
| identities | B identifiers | source split, filename, core start |

RGB payload per full input window is 1,769,472 bytes; storing it as float32 would multiply that payload by four. uint8 is retained until future framework/device normalization. The collator rejects empty batches, duplicate identities, mixed roles, inconsistent image shapes, nonbinary targets, invalid mask types/shapes, supervision outside a core and invalid virtual indices. Batch arrays are independent of their source samples. Final non-full batches are emitted, so validation coverage is not truncated. The model batch size is not fixed; the real integration used four only as a test configuration.

Fifteen collation tests passed, covering channel order, contiguity, dtype, field alignment, identity, buffer independence, error handling and preservation of a 2+2+1 partial-batch sequence.

### 9.3 Real multi-video integration (job 36537)

The real test instantiated each complete role inventory using pinned manifests and selected two deterministic videos per role. Training/validation each included a positive and a reference-negative-only video; supplemental included a hard-positive and a gradual-positive video. The selection was restricted to 132–6,000 decoded frames for the smoke test.

| Role | Filename | Total source frames | Selected windows |
| --- | --- | ---: | ---: |
| Training | `6IIhWg2u8JtCtgvk8L3SAA__.mp4` | 1,477 | 12 |
| Training | `Egw-qN4nT6~O-pltKj8L8g__.mp4` | 370 | 3 |
| Validation | `3590421509.mp4` | 3,716 | 29 |
| Validation | `6kGLQPsPs~v6penMMCljOg__.mp4` | 467 | 4 |
| Supplemental | `3548314209.mp4` | 3,048 | 1 |
| Supplemental | `b35NYwOaMAqpAslMfzhkHA__.mp4` | 1,803 | 6 |
| **Total** | **6 videos** | **10,881** | **55** |

The 10,881 frames are the total source lengths of the six selected videos, not the count of selected supervised positions. Supplemental selection omits unsupervised windows while the default full-stream validation still drains the whole source.

| Integration result | Training | Validation | Supplemental |
| --- | ---: | ---: | ---: |
| Verified window membership | 15 | 33 | 7 |
| Batches at pilot B=4 | 4 | 9 | 2 |
| Last partial batch size | 3 | 1 | 3 |
| Hard supervised positives | 0 | 61 | 2 |
| Gradual supervised positives | 10 | 0 | 150 |
| Hard supervised negatives | 1,845 | 4,120 | 0 |
| Gradual supervised negatives | 1,835 | 4,181 | 0 |
| Elapsed seconds | 3.698 | 1.347 | 4.525 |
| Membership and bytewise content | PASS | PASS | PASS |

All 55 windows and 15 batches preserved the expected identities, effective supervision and per-sample bytewise signatures across collation. The supplemental examples contributed 152 positive channel positions and zero supervised negatives. The complete inventory totals of 162,717 training, 18,049 validation and 7,358 supplemental eligible windows were verified during dataset construction; the actual end-to-end video/batch execution was restricted to the six selected videos. This distinction must be maintained.

A second interface check instantiated a 40-window stratified training subset with category counts 16 reference-negative-only, 12 hard-only, 8 gradual-only and 4 both, from 40 unique videos. The check verified membership only, with no decoding. It does not duplicate the separate two-window real sparse pipeline validation.

## 10. Consolidated configuration and reproducibility (05.12)

The original component configurations remain separate. The new `configs/dataset/clipshots_pipeline_v1.json` records the selected candidate, all five component-configuration hashes, source hashes and 13 evidence hashes. The consolidation procedure verified implementation defaults against the recorded spatial, target, temporal and category-weight configuration. It records the current role/window inventory and successful regression. It is explicitly a provenance/reference descriptor rather than an automatic runtime configuration loader.

| Repository configuration | SHA-256 |
| --- | --- |
| `configs/dataset/clipshots_pipeline_v1.json` | `9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92` |
| `configs/dataset/clipshots_preprocessing_v1.json` | `1a37ca78d5e44547022db8ecba4b2f1617edb88b8f604e4d6629cedcfb358e30` |
| `configs/dataset/clipshots_sampling_v1.json` | `34b01da304c43b92ebe84ee9e972fcea042b1eb0c421195d5cb54b7e72a92ad9` |
| `configs/dataset/clipshots_split_v1.json` | `903b1ab70da2de9827eeaf15aa5c1620eff070a835d6760799c199f1f2910b92` |
| `configs/dataset/clipshots_targets_v1.json` | `a22fc2741b8ac0c8c85827515da538294aeecb5a26897fc09ab7c277b9b112a2` |
| `configs/dataset/clipshots_windows_v1.json` | `8d9394d9a469bc9a5e5a20c3a6946ca46d1a1ce3cfd75d56f86290b75d2d3f1f` |

A persistent job wrapper was added at `slurm/preprocessing/phase05_validation.sbatch`. It supports geometry-training, geometry-remaining, benchmark, dataset-interface and regression procedures, with explicit CPU resources and environment binary paths. The original source scripts and evidence retain the already-executed job provenance; many exploratory jobs were submitted using inline `sbatch --wrap`. The new wrapper passed `bash -n` but has not itself been submitted or executed. Its checksum is `05ab17c819fe5de2b7890a904464f9454ca2f36de64dcf2bfa7334154ac29400`.

Representative commands from the repository root:

```bash
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1

micromamba run -n sbd-ml python -m unittest discover -s tests/unit -v

sbatch --cpus-per-task=4 \
    slurm/preprocessing/phase05_validation.sbatch geometry-remaining

sbatch slurm/preprocessing/phase05_validation.sbatch benchmark

sbatch slurm/preprocessing/phase05_validation.sbatch dataset-interface
```

The geometry audit compares existing output bytes before reusing a fixed filename; benchmark and dataset-interface evidence use job-specific filenames. New timing runs need not reproduce identical elapsed times or whole report hashes. Compare their pinned plans, source and output-content signatures instead of demanding equal timing metadata. Do not rerun or overwrite evidence simply because a report hash includes new elapsed-time measurements. The wrapper does not currently orchestrate every Phase 05 audit or generate the entire preprocessing inventory as a single task graph; the individual scripts and documented evidence remain the reusable workflow components.

### 10.1 Full regression

The final user-executed command discovered all tests in `tests/unit` using the sbd-ml environment. The strengthened checksum test passed. The intentional gzip CRC failure in the extraction corrupt-archive test is expected negative-test output, not a regression failure.

| Test module | Scope | Passed |
| --- | --- | ---: |
| test_extract_clipshots.py | Prior Phase 03 extraction | 21 |
| test_spatial.py | Spatial processing | 16 |
| test_targets.py | Annotation targets and masks | 19 |
| test_temporal.py | Temporal window representation | 17 |
| test_sampling.py | Membership selection | 14 |
| test_video.py | Decoder and geometry | 13 |
| test_buffer.py | Sequential bounded cache | 14 |
| test_pipeline.py | Single-video integration | 7 |
| test_dataset.py | Multi-video dataset interface | 12 |
| test_collate.py | Batch collation | 15 |
| **Phase 05 subtotal** | | **127** |
| **Full regression** | | **148** |

Reported result: Ran 148 tests in 0.208s, OK. Real-video and synthetic VFR integration runs are separate evidence and are not counted as additional unit tests. No GPU neural model tests were executed.

## 11. Evidence inventory and repository scope

Evidence paths below are relative to the external dataset root. SHA-256 values are transcribed from cluster output and the consolidated configuration; the remote bytes have not been independently retrieved by the report writer.

| Evidence artifact | SHA-256 |
| --- | --- |
| `audit/spatial_candidate_analysis.json` | `95e0833e688c5f9b742f2392ef6399128f972251acd3e4506b3e5983789fc62d` |
| `audit/training_display_geometry.jsonl` | `216685e51a7623c64a85cec06fdcd89af7003420b0e7f5afcdca6276affd9df1` |
| `audit/display_spatial_candidate_analysis.json` | `aa04cfe4c196c9e5f929db635d8c9f562d1a61ee8655e48b0cfb99aed19b0e77` |
| `audit/spatial_smoke_v1.json` | `94ee93c6012428a571e4cb384058858e05f57c3badc9a8b6b168963fd98f44c2` |
| `audit/target_coverage_v1.jsonl` | `739e0bd694fb105b78ac15aca86dc5d19c93ed8fa5eca78c587558b89b6f75e3` |
| `audit/target_coverage_v1_summary.json` | `b5c79628797f3fdbbc9beb00a3c78977be24506500b3388678cfe544a0b2c87f` |
| `manifests/development_window_index_v1.jsonl` | `e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316` |
| `manifests/development_window_index_v1_summary.json` | `03fa4672385decb714f4c773e6845c9b004341508a6ffb230d9e7f8214c2faf3` |
| `audit/sampling_simulation_v1.json` | `f41edb74b63f85b1fef5caa3da86cbed38df04b102f7bfae0e105ac800943aee` |
| `audit/decoder_validation_36514.json` | `0c5bcf41fae6c836bc2cff57780a4c54bc068af899535d68859fe656f9d39c60` |
| `audit/pipeline_validation_36515.json` | `de37e7f20c7c3cb91818e18942d1a49eb9000565db27b198972ac6d5e7162920` |
| `audit/display_geometry_supplemental_test_validation.jsonl` | `c3d9ecbacb796e6117cc7e5c22f8985b0975d4b8f40826ea90cab9e30b917491` |
| `audit/preprocessing_benchmark_36520.json` | `5d230dbbf815a20772580600a350325a738cbaed1eba0ebee36d45614a0bcc68` |
| `audit/dataset_interface_validation_36537.json` | `66664be943491cd704068bdd9a4d36e21cc22f045285eb5c0f802ef603b6aa72` |

The observed repository status before importing this report listed 35 new intentional source/configuration/test/Slurm files:

- Five new JSON configurations in `configs/dataset/`: preprocessing, targets, windows, sampling and the unified pipeline descriptor. The Phase 04 split configuration remains unchanged.
- Nine reusable data modules in `src/shot_detection/data/`: spatial, targets, temporal, sampling, video, buffer, pipeline, dataset and collate.
- Eleven scripts in `scripts/dataset/`:
  - `analyze_spatial_candidates.py`
  - `inspect_display_geometry.py`
  - `analyze_display_candidates.py`
  - `validate_spatial_real_videos.py`
  - `audit_target_coverage.py`
  - `audit_temporal_windows.py`
  - `validate_sampling_strategy.py`
  - `validate_video_decoder.py`
  - `validate_preprocessing_pipeline.py`
  - `benchmark_preprocessing.py`
  - `validate_dataset_interface.py`
- Nine corresponding unit-test modules in `tests/unit/`.
- One persistent Slurm validation wrapper.

The phase report and reconciled README, roadmap, decision and status documents are additional intended closure files. Dataset videos, original annotations, external JSONL audits, plots, environment binaries, temporary files and runtime logs are not to be added to Git. Preserve the earlier report versions and repository checkpoint from the original shot-boundary-detection project.

## 12. Decisions and open limitations

The following decisions should be reconciled with the current decision register rather than assigned identifiers without checking it:

1. Record the author's scoped authorization to perform Phase 05 while instructor approval remains pending; do not treat it as approval from the instructor.
2. Adopt display-aware RGB letterboxing at 64 × 36 as the initial candidate, retain alternatives for controlled ablation, and prioritize SAR/DAR-aware geometry over encoded-shape-only analysis.
3. Implement independent hard/gradual arrival-frame targets and boolean supervision masks with first-frame exclusion, invalid-region ambiguity masking and positive-only supplemental behavior, as required by Phase 04.
4. Adopt initial 256-position windows with 63/131/62 left/core/right partitioning, disjoint global cores and virtual/context mask exclusion, subject to future model boundary/receptive-field validation.
5. Keep exhaustive training membership as the primary candidate, preserve all validation windows, and retain deterministic stratified rotating subsets as an optional experiment; separate membership from batch-order scheduling.
6. Use sequential FFmpeg RGB decoding and a bounded streaming cache as the primary preprocessing approach, based on correctness and memory findings rather than an unsupported speed claim.
7. Adopt an iterable role-isolated dataset and contiguous uint8 BTCHW collation with explicit metadata and preserved partial batches. Defer framework transfer, normalization, batch order and parallelism decisions to model integration.
8. Pin configuration, source and validation-evidence hashes; maintain preprocessing configuration as an auditable reference, not an already-functional runtime configuration system.

Reservations requiring explicit tracking:

- Instructor approval remains unconfirmed. Author authorization is distinct from academic approval and the prior decision gate must be reconciled before the next substantive phase.
- The model, PyTorch GPU environment and TensorFlow baseline GPU environment are not validated or trained here. No final comparison, accuracy, efficiency or generalization claim is available.
- Source label omissions, contradictory duplicates, source-zero-byte exclusion and potential recoded/visual duplicates remain open dataset limitations. Reference-based negatives are not guaranteed true negatives.
- Invalid-region and supplemental masks are now implemented and tested at the data level; correct masked loss computation, normalization by effective supervision, handling of zero-supervision batches, supplemental weighting and model gradient behavior remain unverified.
- Context sizes are preliminary; actual convolutional receptive field, zero-padding behavior, embedding difference at video boundaries and full-video versus stitched-window model-output equivalence require explicit tests.
- Geometry metadata was inspected for all active videos, but real spatial transformation and the unified full decoding pipeline were tested on subsets, not independently executed end-to-end for each of the 5,889 active videos. General rotated/matrix-bearing videos are unsupported by the current decoder.
- The candidate resolution was chosen from metadata utilization, not accuracy. Future ablations must not consult official test results. The generated real-frame smoke figure was not independently inspected in the reported evidence.
- The benchmark is small, CPU-only and includes hashing. It does not isolate all CPU/I/O effects, measure representativeness or establish training throughput. A bounded image buffer is not a bound on total process, model or multi-worker memory. Cache feasibility depends on quota and measured workload.
- Batch-size selection, PyTorch tensor conversion, GPU transfer/normalization, batch shuffling, reproducible multi-worker scheduling, and efficient repeated-epoch workload are deferred.
- The official 500-video test inference pathway and robust one-to-one event evaluator, compatibility wrapper, threshold protocol and runtime comparison remain separate future deliverables.
- The unified JSON descriptor documents validated defaults, but is not automatically driving runtime initialization. Future integration must preserve or explicitly version changes to defaults, checksums and derived manifests.
- The new persistent Slurm wrapper is syntax-checked only. It does not yet orchestrate every exploratory audit. The original executed jobs and externally stored evidence remain the authoritative recorded executions.
- Repository license, baseline license/redistribution, remote configuration, and any personal quota or unverified accelerator limitations from prior phases remain in their corresponding decision/limitation registers.

## 13. Completion criteria and next steps

| Activity | Observed state |
| --- | --- |
| 05.1 Environment and frozen source inspection | Completed |
| 05.2 Spatial candidates and display-aware implementation | Completed as initial candidate |
| 05.3 Temporal target convention | Completed |
| 05.4 Frame-level target generation | Implemented and tested |
| 05.5 Ambiguous and partial supervision masking | Implemented and tested at data level |
| 05.6 Effective supervision audit | Completed across all 5,389 development videos |
| 05.7 Temporal window generation and audit | Completed, 226,462 index rows |
| 05.8 Exhaustive and stratified sampling | Completed and membership-validated |
| 05.9 Decoder, buffer and single-video pipeline | Implemented, synthetic and real smoke checks passed; metadata inspected for active set |
| 05.10 Storage and throughput comparison | Preliminary controlled pilot completed |
| 05.11 Dataset interface and collation | Implemented and tested; six-video real smoke test |
| 05.12 Configuration, Slurm wrapper and regression | Consolidated, 148/148 tests; wrapper syntax-checked |
| 05.13 Phase report | Prepared; import and integrity verification pending |
| 05.14 Coordination document updates and Git closure | Pending |

The substantive Phase 05 preprocessing objectives are met with documented reservations. The initial experimental data path is ready for model integration but does not establish a trained or final detector. Before closure, import this report into docs/phases, verify its digest and previously committed report digests, recheck pinned inputs and the starting checkpoint, reconcile the README and decision/status/roadmap documents, stage only intentional files and verify the resulting Git checkpoint.

The next phase should use the existing roadmap, the author's explicitly scoped authorization and the unresolved instructor response. Architecture design and subsequent PyTorch GPU implementation will need to establish the actual receptive field, masked loss semantics, model capacity, memory/throughput and boundary consistency before full training. Keep all 500 official test videos separate until the final experiment configuration is frozen.

---

**Evidence basis:** Phase 02 preliminary architecture study, Phase 03 acquisition and Phase 04 dataset analysis reports, plus user-supplied cluster terminal outputs dated December 21, 2026, including software inspection, candidate audits, 127 Phase 05 unit tests, real/synthetic integration outputs, benchmark and sampler reports, the consolidated configuration, and the 148-test regression receipt. All remote execution was performed by the author. This report summarizes the supplied evidence; it does not claim independent access to the remote cluster or independent execution of the reported commands by the report writer.
