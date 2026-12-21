# Phase 04 — Dataset Analysis

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Execution dates:** 2026-12-20 to 2026-12-21  
**Repository:** `lightweight-shot-boundary-detection` (branch `main`)  
**Starting checkpoint:** `e74e38aace620c791f6e4a4236aa5be3db9478b6` — Complete Phase 03 ClipShots dataset acquisition and validation  
**Status:** Dataset analysis, candidate selection, deterministic split generation and statistical figure generation completed with documented reservations; report import, final reproducibility checks, coordination documentation and Git closure pending

## 1. Objective and scope

Phase 04 examined the locally acquired ClipShots release to establish a defensible, reproducible basis for the original lightweight shot boundary detection (SBD) model. Physical integrity and decodability were established in Phase 03; those properties do not guarantee label validity or completeness. This phase therefore investigated annotation schemas, temporal indices, malformed intervals, transition distributions, content duplicates, supplemental supervision, and development-only training/validation partitioning.

The intended final comparison remains the proposed original neural model, PySceneDetect and TransNetV2 on all 500 official test videos. No model was implemented, trained, tuned or evaluated in this phase. Training data were not physically modified, no video was deleted, no resized frame cache was created, and no dataset was redistributed.

The instructor's approval of the revised project has not been reported as received. The author authorized continuing dataset preparation in Phase 03 and proceeded with the technical dataset analysis in Phase 04. This does not constitute instructor approval or authorization to assume that the substantive model-design and training gate has been satisfied.

The test annotations were inspected for dataset integrity and descriptive statistics, including class and duration distributions; the test set is therefore not a completely unseen annotation collection. No test predictions or model-performance measurements were obtained, and test statistics must not drive architecture choices, loss weights, checkpoint selection or thresholds. Those decisions are to be developed using training and validation data only.

## 2. Source snapshot and annotation schema (04.1)

### 2.1 Starting dataset

The canonical source is the Phase 03 inventory at `$HOME/datasets/clipshots/manifests/dataset_manifest.jsonl`, with SHA-256:

`f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00`

| Official source split | Source records | Decodable videos | Decoded frames |
| --- | ---: | ---: | ---: |
| train | 3,657 | 3,656 | 23,523,366 |
| only_gradual | 1,760 | 1,760 | 5,907,246 |
| test | 500 | 500 | 3,241,806 |
| **Total** | **5,917** | **5,916** | **32,672,418** |

All non-empty videos were physically hash-verified and strictly decoded in Phase 03. The source training record `5186782609.mp4` is unavailable because its archive member has zero bytes and its annotated frame count is zero. It is retained in the source inventory rather than silently removed or substituted.

The three original JSON annotation files were preserved outside Git, with the following digests:

| File | SHA-256 |
| --- | --- |
| `annotations/train.json` | `5a0b4f80760efaac287043240c3829fd3e3369b22b9b062df0270f6fa6660bc0` |
| `annotations/only_gradual.json` | `e53ca4911a8d773b9b760415f0a12455f0792e249126a7dd04bde56b36beaa53` |
| `annotations/test.json` | `8fc882eef50ef769ce210ae7e2d0de51fc1a9b6348ec487df5b573815c5dee76` |

### 2.2 Schema

Each annotation source is a JSON object keyed by video filename. Every one of the 5,917 values has exactly the fields `frame_num` and `transitions`. The former is represented as a floating-point JSON number, despite denoting an integral count; the latter is a list of temporal interval pairs.

Representative training example: `-2e4jusnpgk.mp4`, `frame_num = 4111.0`, 45 intervals, beginning with `[0,1]`, `[88,89]`, `[91,92]`. Representative supplemental example: `-96lap9jYibdZbCgpB8pBw__.mp4`, `frame_num = 3195.0`, 14 intervals, beginning with `[174,175]`, `[222,223]`, `[252,253]`.

The sample from the supplemental source already illustrates that this source is not literally restricted to gradual intervals.

## 3. Annotated, container and decoded frame counts (04.2)

The annotation-declared frame count was compared to the container's reported frame count and the actual number of frames emitted by the successful full decode campaign.

| Split | Annotation frames | Actual decoded frames | Exact per-video matches | Unavailable |
| --- | ---: | ---: | ---: | ---: |
| train | 23,523,366 | 23,523,366 | 3,656 | 1 |
| only_gradual | 5,907,246 | 5,907,246 | 1,760 | 0 |
| test | 3,241,806 | 3,241,806 | 500 | 0 |
| **Total** | **32,672,418** | **32,672,418** | **5,916** | **1** |

All available videos matched for both annotation-versus-decoded and container-versus-decoded comparisons; every decoded-minus-annotated difference was zero. This removes a significant source of temporal alignment uncertainty for this audited release. It does not by itself establish the semantic correctness of each annotated interval.

Output: `audit/frame_count_analysis.jsonl` (SHA-256 `37db925eab8857f88c4d25d2681e982f6cc2298c5fdfe2d3cdda1bc4afea6648`).

## 4. Temporal representation and official evaluation source (04.3)

The archived upstream ClipShots checkout was inspected locally in the previous repository:

- Git revision: `8d033e2591c23b00806179676e0a0b7461468281`.
- `README.md`: `c6775d936df4648205e75828e7b26d9cea45e6884a619e2fb372db3263671d1b`.
- `tools/evaluate.py`: `59fb73801c305adab9ff2cc84c0e29f536bbdf88440d2a24a75bb0b4aa917dfc`.

The inspected official evaluator defines a cut by `end - begin == 1` and a gradual transition by `end - begin > 1`. Its overlap predicate accepts a shared endpoint. Observed annotations include start index zero and end index equal to the last frame index; no interval ended exactly at the frame count. These observations support using zero-based, closed event endpoints.

For a video with N decoded frames, this project defines valid event geometry as:

```text
0 <= begin < end < N
hard cut:       end - begin == 1
gradual event:  end - begin > 1
```

This is separate from the model's target-frame convention: hard cuts are mapped to the arrival frame, and gradual transitions to frames begin+1 through end, inclusive. For example, [99,100] produces a hard target on frame 100; [200,215] produces 15 nominal gradual target frames. The count end-begin denotes the number of inter-frame steps, not the number of frames in the closed interval. No time-based duration in seconds is inferred from this count alone.

### 4.1 Boundary conditions observed

| Condition | train | only_gradual | test |
| --- | ---: | ---: | ---: |
| Start index equals zero | 62 | 14 | 17 |
| Negative start index | 0 | 0 | 0 |
| Negative end index | 0 | 0 | 0 |
| End equals last frame index | 61 | 7 | 13 |
| End equals frame count | 0 | 0 | 0 |
| End exceeds frame count | 0 | 5 | 0 |
| Start outside video | 0 | 5 | 0 |
| Nonpositive interval length | 98 | 6 | 5 |

The five out-of-bounds intervals in only_gradual are counted in both the end and start observations but only once as invalid events.

### 4.2 Evaluation caveats

The official evaluator loops over each reference interval and independently looks for an overlapping prediction. It does not consume matched prediction intervals. One broad prediction may therefore match multiple references, leading to a nominal precision greater than one. For example, two reference intervals [1,2] and [4,5] and one prediction [1,5] would produce two matches under the inspected helper.

Additional observations:

- The overall reference matching call receives raw intervals, while the combined reference denominator is the sum of the cut and gradual subsets. Invalid intervals may therefore be treated inconsistently in the overall calculation.
- The F1 helper has no explicit guard for the case where both precision and recall are zero.
- Missing prediction entries for reference videos trigger an exception; the full test inventory must be supplied.

These are static observations from the inspected source, not benchmark measurements. A later evaluation phase should implement and test a bounded one-to-one event matching protocol using the valid reference events, with explicitly documented tolerance and transition-type handling. If official-evaluator results are also reported for comparability, distinguish the official calculation from the primary corrected protocol and disclose its limitations. The exact final scoring and zero-denominator conventions are not implemented or frozen here.

## 5. Annotation interval audit (04.4)

All raw interval entries were checked for valid geometry, chronological ordering, duplicate interval pairs and overlaps. Strict overlap is distinguished from two closed intervals merely touching at a shared endpoint.

| Measure | train | only_gradual | test | Total |
| --- | ---: | ---: | ---: | ---: |
| Raw intervals | 148,928 | 10,385 | 7,209 | 166,522 |
| Valid geometry | 148,830 | 10,374 | 7,204 | 166,408 |
| Invalid geometry | 98 | 11 | 5 | 114 |
| Valid hard cuts | 117,456 | 4,536 | 4,903 | 126,895 |
| Valid gradual transitions | 31,374 | 5,838 | 2,301 | 39,513 |
| Videos with invalid intervals | 59 | 8 | 5 | 72 |
| Videos without valid intervals (including unavailable records) | 1,351 | 758 | 158 | 2,267 |
| Duplicate intervals | 0 | 0 | 0 | 0 |
| Videos with unsorted intervals | 0 | 0 | 0 | 0 |
| Strictly overlapping interval pairs | 0 | 0 | 0 | 0 |
| Touching interval pairs | 488 | 173 | 28 | 689 |
| Videos with touching intervals | 200 | 96 | 16 | 312 |

No structurally malformed interval pair was reported. There were 109 nonpositive-length intervals (98 train, six supplemental, five test) and five out-of-bounds intervals, all in the supplemental source. Thus 114 of 166,522 raw entries (approximately 0.0685%) were invalid.

Further development-only diagnostics separated 78 zero-length and 20 reversed training intervals; six supplemental intervals had zero length and five were out of bounds. Every affected development video still had at least one valid interval. No individual test anomaly was repaired or relabeled. All original JSONs and affected source-video records remain intact.

The chosen project rule is to reject invalid geometry as a positive event and protect ambiguous training positions with a mask rather than invent a corrected annotation. The exact clipped mask bounds and behavior on intersection with valid targets must be implemented and unit-tested during preprocessing. On the official test split, all 500 video identities are preserved; the reference protocol will disclose the five invalid entries excluded from the valid event inventory rather than silently dropping their entire videos.

## 6. Transition distributions and nominal imbalance (04.5–04.7)

### 6.1 Video-level categories

Categories are derived solely from valid annotation intervals, not a visual judgment of whether editing transitions really occur.

| Category | train (available) | only_gradual | test |
| --- | ---: | ---: | ---: |
| Both hard and gradual | 1,218 | 414 | 162 |
| Hard only | 799 | 331 | 80 |
| Gradual only | 289 | 257 | 100 |
| No valid annotations | 1,350 | 758 | 158 |
| **Available video count** | **3,656** | **1,760** | **500** |

The unavailable training record is classified separately. A video with no valid annotation is not automatically a verified negative video.

### 6.2 Event count distributions

Percentiles in the transition distribution audit use the nearest-rank convention.

| Valid events per available video | train | only_gradual | test |
| --- | ---: | ---: | ---: |
| Minimum | 0 | 0 | 0 |
| Mean | 40.7084 | 5.8943 | 14.4080 |
| 25th percentile | 0 | 0 | 0 |
| Median | 5 | 1 | 4 |
| 75th percentile | 38 | 6 | 19 |
| 90th percentile | 82 | 19 | 44 |
| 95th percentile | 127 | 29 | 60 |
| 99th percentile | 698 | 54 | 96 |
| Maximum | 4,301 | 134 | 286 |

The main development source is strongly heterogeneous and contains a long event-count tail. The very high training maximum is an observed descriptive statistic, not evidence that the video is necessarily inaccurate. Video-level stratification and later window-level sampling serve different purposes; stratification alone does not ensure balanced batches or identical event densities.

### 6.3 Gradual transition duration

Duration is expressed as end-begin in frames.

| Statistic | train | only_gradual | test |
| --- | ---: | ---: | ---: |
| Count | 31,374 | 5,838 | 2,301 |
| Minimum | 2 | 2 | 2 |
| Mean | 12.8937 | 18.7395 | 16.3625 |
| 25th percentile | 2 | 10 | 8 |
| Median | 10 | 17 | 14 |
| 75th percentile | 19 | 25 | 23 |
| 90th percentile | 28 | 34 | 30 |
| 95th percentile | 36 | 41 | 36 |
| 99th percentile | 52 | 62 | 58 |
| Maximum | 243 | 380 | 91 |

The main training distribution motivates examining temporal context at several scales in the future original CNN/TCN implementation. The selected receptive field and window size will be determined using the final training and validation data, not the descriptive test statistics. No particular architecture hyperparameter has been selected by this analysis.

### 6.4 Nominal frame-level class coverage

A hard interval maps to one target frame; a gradual interval maps to end-begin target frames. The verified absence of strict overlaps between valid intervals permits summing these frame counts without double counting under the chosen arrival-frame convention, even where closed event endpoints touch.

| Measure | train | only_gradual | test |
| --- | ---: | ---: | ---: |
| Decoded frames | 23,523,366 | 5,907,246 | 3,241,806 |
| Nominal hard-marked frames | 117,456 | 4,536 | 4,903 |
| Nominal gradual-marked frames | 404,526 | 109,401 | 37,650 |
| Nominal unmarked frames | 23,001,384 | 5,793,309 | 3,199,253 |
| Hard-marked percentage | 0.499316% | 0.076787% | 0.151243% |
| Gradual-marked percentage | 1.719677% | 1.851980% | 1.161390% |
| Unmarked percentage | 97.781006% | 98.071233% | 98.687367% |

These are pre-selection, pre-mask descriptive quantities. Unmarked does not mean manually confirmed background, and the nominal counts must not be used as if they were the eventual effective loss denominators. In particular, the first frame and invalid annotation regions are not yet masked in these figures. The later preprocessing and training phases must recompute actual supervision coverage on the training partition only.

The extreme imbalance motivates evaluating weighted binary cross-entropy, focal loss and balanced temporal-window sampling during development. Frame accuracy alone is not an adequate primary metric: on the main source, an always-unmarked prediction would appear correct on roughly 97.8% of nominal frame labels while detecting no transitions. Event-level precision, recall and F1 are appropriate primary evaluation candidates.

## 7. Supplemental source semantics (04.8)

The local upstream README identifies train and only_gradual as training resources and explains that supplemental gradual annotations compensate for insufficient gradual events in the main source. The observed supplemental inventory includes 4,536 valid hard cuts and 5,838 valid gradual events. Of its 1,760 videos, 331 have only hard-cut annotations, 414 have both types, 257 have only gradual annotations and 758 have no valid annotations.

The source name does not justify treating all unmarked positions as verified negatives for either class. The main baseline training and validation partitions are derived only from the official train source. The supplemental source is reserved separately for a later positive-only, partial-supervision experiment. Positive labels are supported at valid annotated target positions; unmarked positions are unknown and must have no direct supervised loss by default. A positive in one class does not automatically imply a reliable negative in the other class in this supplemental setting. The loss implementation and any weighting of supplemental batches remain to be tested.

After duplicate handling there are 1,752 supplemental candidates, 996 with at least one valid annotation and 756 with none. The latter cannot directly contribute a positive-only supervised loss; they remain tracked as potential unlabeled data rather than being represented as confirmed negative examples. A supplemental experiment is conditional on the later model-design and implementation gates, not a completed experiment.

## 8. Exact content duplication and annotation disagreement (04.9)

The Phase 03 video SHA-256 values were grouped without rereading the 49 GB of physical video payloads.

| Measure | Result |
| --- | ---: |
| Available source video records | 5,916 |
| Distinct byte-content hashes | 5,897 |
| Exact duplicate groups | 19 |
| Groups containing exactly two records | 19 |
| Redundant byte-identical copies | 19 |
| Duplicate groups entirely in train | 12 |
| Duplicate groups entirely in only_gradual | 7 |
| Duplicate groups entirely in test | 0 |
| Cross-official-split duplicate groups | 0 |
| Development/test exact duplicate groups | 0 |

No byte-identical content leakage was detected across official split boundaries. This result is limited to exact file identity: two encodings, different crops, altered excerpts or visually similar versions of the same content may have different hashes. Visual near-duplicate leakage has not been ruled out and was not tested. No claim of total semantic independence between splits is made.

### 8.1 Duplicate annotation consistency

The original annotation objects and sets of valid event intervals were compared for each of the 19 pairs. Exact interval equality does not allow tolerance or fuzzy matching.

| Classification | train | only_gradual | Total |
| --- | ---: | ---: | ---: |
| Identical original annotations | 5 | 6 | 11 |
| Different original objects, identical valid interval sets | 0 | 0 | 0 |
| Conflicting valid interval sets | 7 | 1 | 8 |
| **Total** | **12** | **7** | **19** |

All paired frame counts were checked to match. For eight conflicting pairs, exact interval agreement was calculated as the size of the interval-set intersection divided by the size of the union.

| Split | File A | File B | A events | B events | Common | A only | B only | Jaccard |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| only_gradual | 2492075209.mp4 | 2566633209.mp4 | 6 | 24 | 3 | 3 | 21 | 0.111111 |
| train | 4639449209.mp4 | 4824531309.mp4 | 100 | 86 | 53 | 47 | 33 | 0.398496 |
| train | 4761160709.mp4 | 4813948409.mp4 | 125 | 123 | 107 | 18 | 16 | 0.758865 |
| train | 5169249809.mp4 | 5169516509.mp4 | 0 | 126 | 0 | 0 | 126 | 0.000000 |
| train | 5207183709.mp4 | 5207817609.mp4 | 78 | 78 | 72 | 6 | 6 | 0.857143 |
| train | 3982497609.mp4 | 3986991009.mp4 | 63 | 62 | 62 | 1 | 0 | 0.984127 |
| train | 4561508909.mp4 | 4639366509.mp4 | 55 | 56 | 55 | 0 | 1 | 0.982143 |
| train | 4724438209.mp4 | 5014768309.mp4 | 83 | 85 | 68 | 15 | 17 | 0.680000 |

The same byte-content with zero annotations in one record and 126 in the other establishes that annotation absence is not a dependable indicator of annotation completeness. It does not establish which individual disputed labels are correct, nor does it quantify the missing-label rate of the rest of the dataset.

The conservative initial policy is to select the lexicographically first filename for a pair with identical annotations and to exclude both copies of a pair with conflicting annotations from supervised development. No disputed interval is fabricated, merged or arbitrarily declared correct. Conflicting videos may be revisited after separately documented manual review. This approach prevents over-weighting identical examples, prevents a duplicate from being split across training and validation, and avoids choosing between incompatible ground-truth records without evidence.

The duplicate audit was conducted through inline Python diagnostics; the duplicate-annotation JSONL audit is retained as a pinned input to the versionable split generator. Its full byte-level output is outside Git.

## 9. Supervision policy and selection (04.10)

The proposed policy is encoded in `configs/dataset/clipshots_split_v1.json`. Its data-selection portion has been implemented and exercised; its target tensor and masking portion is a specification for the preprocessing phase.

| Case | Policy |
| --- | --- |
| Valid hard event | Target arrival frame end |
| Valid gradual event | Target frames begin+1 through end |
| Primary training/validation source | Reference-based supervision: annotated positive targets and unmarked reference negatives, subject to masks |
| No valid annotation in primary source | Keep identifiable as weak reference-negative examples, not as verified no-transition sequences |
| First frame | Mask because no preceding frame exists for this target convention |
| Invalid interval | Exclude from positive event geometry; mask clipped ambiguous region where defined |
| Mask intersecting positive target | Mask overrides positive supervision |
| Supplemental source | Positive-only partial supervision; unknown/unmarked labels do not incur loss |
| Exact identical annotation duplicate | Keep one deterministic representative |
| Conflicting duplicate annotation | Exclude all copies from active supervised development |
| Unavailable source | Retain inventory row, exclude from active data |
| Official test | Evaluation only, preserve all official video identities |

The choice to use reference-negative labels in the main source is pragmatic rather than a guarantee of annotation completeness. Subsequent experiments can assess sensitivity to the no-valid-annotation subgroup, using development data only. The invalid-region mask algorithm, handling of simultaneous labels, actual effective class balance, model output representation, and training-loss details remain implementation tasks.

### 9.1 Resulting candidate selection

| Official source | Available | Identical redundant records excluded | Conflicting records excluded | Active candidates | Candidate decoded frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3,656 | 5 | 14 | 3,637 | 23,449,319 |
| only_gradual | 1,760 | 6 | 2 | 1,752 | 5,871,911 |
| test | 500 | 0 | 0 | 500 | 3,241,806 |
| **Total** | **5,916** | **11** | **16** | **5,889** | **32,563,036** |

One additional unavailable record is retained outside the available denominator. The 27 available exact-file records excluded correspond to 11 redundant copies and 16 conflicting records from eight content groups. The final candidate collection retains 99.54% of all decodable source records and 99.67% of decoded source frames; 109,382 decoded frames are associated with excluded available records. Counters refer to original video records, not additional physical deletion or a new extracted copy.

| Candidate category | train | only_gradual | test |
| --- | ---: | ---: | ---: |
| Both | 1,207 | 412 | 162 |
| Hard only | 796 | 328 | 80 |
| Gradual only | 288 | 256 | 100 |
| No valid annotations | 1,346 | 756 | 158 |
| **Total** | **3,637** | **1,752** | **500** |

## 10. Deterministic training/validation split (04.11)

### 10.1 Algorithm and configuration

The script `scripts/dataset/build_clipshots_splits.py` consumes the SHA-256-pinned canonical dataset manifest, duplicate-annotation audit and video transition profile. It verifies source sizes and digests, groups video content hashes and records a role for every source record. A cross-official-split byte-identical group causes a failure under this version rather than being silently assigned.

Only candidate videos originating from official train are eligible for training or validation. The validation fraction is 10%, stratified by the four valid-event presence categories. The target validation count is rounded to the closest whole video for the observed inventory (364). Per-category integer allocations use the largest-remainder method with deterministic category-name tie-breaking.

Within each stratum, candidates are ranked by SHA-256 of the UTF-8 string consisting of seed, colon and the content SHA-256. The seed is 42; sorting by filename provides a deterministic secondary key. The first allocated records enter validation and the rest enter training. This is a deterministic seed-dependent ranking, not a call to a runtime pseudo-random generator.

All supplemental candidates retain the supplemental role. All 500 official test records retain the test role, with no transition category used for their partition assignment. Test categories appearing in the descriptive dataset audit are not used in the training/validation stratification.

### 10.2 Actual split

| Role | Original records | Decoded frames in active role |
| --- | ---: | ---: |
| training | 3,273 | 21,108,285 |
| validation | 364 | 2,341,034 |
| supplemental | 1,752 | 5,871,911 |
| test | 500 | 3,241,806 |
| excluded_conflict | 16 | Not counted in active frames |
| excluded_redundant | 11 | Not counted in active frames |
| excluded_unavailable | 1 | Not counted in active frames |
| **Total** | **5,917** | **32,563,036** |

Validation is 10.0082% of primary candidate videos and 9.9834% of primary candidate frames.

| Category | Training | Validation | Combined |
| --- | ---: | ---: | ---: |
| Both | 1,086 | 121 | 1,207 |
| Gradual only | 259 | 29 | 288 |
| Hard only | 716 | 80 | 796 |
| No valid annotations | 1,212 | 134 | 1,346 |
| **Total** | **3,273** | **364** | **3,637** |

Stratification balances the presence/absence category proportions; it does not explicitly balance duration, resolution, event count, camera source, subject identity or content clusters beyond exact byte hashes.

### 10.3 Split outputs and observed checks

The initial generation succeeded and reported:

- all 5,917 source records accounted for;
- unique active content hashes across all roles;
- preservation of the full official 500-video test set;
- expected final role counts;
- both split outputs saved successfully.

`manifests/development_split_v1.jsonl` records source split, filename, relative path, video hash, decoded frame count, assigned role, supervision mode and the development category where applicable. Excluded records are included for traceability. The companion summary records source digests, configuration hash, output manifest hash, seed, validation percentage, role counts and stratification.

| Output | SHA-256 |
| --- | --- |
| `manifests/development_split_v1.jsonl` | `1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff` |
| `manifests/development_split_v1_summary.json` | `2c54ddfbf16847c3271df264eb08eeec8bcf7652e9c71e71b13774765d2e6c36` |

The write-once behavior refuses to overwrite an existing output with different bytes. A second identical generation and independent role/coverage validation are recommended before Git closure. The initial result was observed; a second run was not yet supplied at the time this report was prepared. There were no new dedicated synthetic unit-test results reported for the Phase 04 code.

Example reproducibility command:

```bash
python3 scripts/dataset/build_clipshots_splits.py \
    --dataset-root "$HOME/datasets/clipshots" \
    --config configs/dataset/clipshots_split_v1.json
```

## 11. Statistical visualizations (04.12)

Five figures were produced by `scripts/dataset/plot_clipshots_statistics.py` using the existing `sbd-ml` micromamba environment and the noninteractive Matplotlib Agg backend. The first execution failed with a KeyError because the script assumed an incorrect profile field name. All input digest checks had passed. The script was corrected to reconstruct normalized visualization profiles directly from the original annotation sources and the split inventory, checking annotated versus decoded frame counts for available records. The corrected execution succeeded and generated all ten files; no source annotation, canonical manifest or split manifest was changed by the correction.

The figures are stored at `$HOME/datasets/clipshots/audit/figures/phase04`, outside the repository. PNG outputs were rendered at 300 DPI; PDF outputs are intended as vector figures for the future LaTeX report. The generated images are descriptive dataset evidence, not model results.

| Figure | Purpose | PNG dimensions |
| --- | --- | --- |
| 01_transition_distribution | Valid hard and gradual event counts by original source | 2660 × 1460 |
| 02_frame_class_imbalance | Nominal class percentages on a logarithmic scale | 2657 × 1460 |
| 03_gradual_transition_duration | Empirical cumulative distribution of valid gradual durations | 2660 × 1449 |
| 04_training_validation_stratification | Relative percentages of development video categories | 2960 × 1459 |
| 05_dataset_composition | Final roles, including exclusions, for all 5,917 source records | 2958 × 1609 |

File identification confirmed five PNG images and five PDF 1.4 documents, and the terminal output reported the following SHA-256 receipts.

| Figure file | SHA-256 |
| --- | --- |
| `01_transition_distribution.pdf` | `a6829b7b52d90c605f7b32035423d527108dc329bba02e7c03b5893a3cbd2a7c` |
| `01_transition_distribution.png` | `ff7e960b294d94d79983f45a3d41678e561cce44c60c190b8581e4a15e8d275e` |
| `02_frame_class_imbalance.pdf` | `b5dc993e307aa0682c68f6dd968e42baca444cb270e4dc22b629680f4cd26b80` |
| `02_frame_class_imbalance.png` | `0303046b2ea0af7ab8de22fd285da2823695e0a45c41e7c6523856f2008c0fff` |
| `03_gradual_transition_duration.pdf` | `16074ef3a6fe4af64c6922fe940352f09b8b1a22da560b241af3732ee225138b` |
| `03_gradual_transition_duration.png` | `1b5d0bc18478e13924081c587f43f37a5aa51718700e61b3cb4d12b0449bd756` |
| `04_training_validation_stratification.pdf` | `3b0489604eecfe25acde8f7580824b2f8c2dc43122502e7ba3295f5c5e6eb676` |
| `04_training_validation_stratification.png` | `2a74da2fede7eb06401a66f813611ac352a3cf913f79958c55545f17c917db74` |
| `05_dataset_composition.pdf` | `dfa2e3615780fc9047add0e1f8f72677f696a1844165dd9253394aa2a434cca8` |
| `05_dataset_composition.png` | `6ed16f7dbf364c71fb79341aeabc475bbee430040b1ecf6358ac8d176000face` |

The hashes identify this generated snapshot. A later regeneration may produce different PDF metadata or library-dependent rendering even with identical statistics. The figure contents have not been independently visually reviewed from the remote files; inspect them before publication or presentation.

Reproduction command:

```bash
micromamba run -n sbd-ml python \
    scripts/dataset/plot_clipshots_statistics.py \
    --dataset-root "$HOME/datasets/clipshots"
```

## 12. Evidence and reusable implementation

All paths in the following table are relative to the external dataset root. Digests are transcribed from the author's terminal evidence, not independently recomputed against the remote filesystem.

| Phase 04 audit artifact | SHA-256 |
| --- | --- |
| `audit/frame_count_analysis.jsonl` | `37db925eab8857f88c4d25d2681e982f6cc2298c5fdfe2d3cdda1bc4afea6648` |
| `audit/annotation_interval_anomalies.jsonl` | `e2c1af73e65d4569496aa5d5e9a449dba5110a0de54f76ca9d3480a4c39a644b` |
| `audit/annotation_interval_summary.json` | `2e8a742a5192aa946f9c4c7eef90d3f8619c0afc82f9582f1ad88fec5e91c075` |
| `audit/video_transition_profile.jsonl` | `d78c99a32838997df0439b4e43ba0b28ea015d40da175078d72ab9f8ecd8c86f` |
| `audit/transition_distribution_summary.json` | `fae48402f3f6dc9f73e92aa729afc13c3abca6a7a56bc7056a0bc0d8318b1bc5` |
| `audit/duplicate_annotation_analysis.jsonl` | `9c46112d083d2660d22533b59d05100e632813610ed34fb5f0b43c87eeb63e5b` |
| `manifests/development_split_v1.jsonl` | `1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff` |
| `manifests/development_split_v1_summary.json` | `2c54ddfbf16847c3271df264eb08eeec8bcf7652e9c71e71b13774765d2e6c36` |

The intended reusable Phase 04 repository additions are:

- `scripts/dataset/analyze_clipshots_frames.py` — frame-count validation.
- `scripts/dataset/analyze_clipshots_intervals.py` — interval anomaly audit.
- `scripts/dataset/analyze_clipshots_distribution.py` — descriptive transition statistics and profiles.
- `configs/dataset/clipshots_split_v1.json` — pinned selection/supervision configuration.
- `scripts/dataset/build_clipshots_splits.py` — deterministic partitioning.
- `scripts/dataset/plot_clipshots_statistics.py` — reproducible visualizations.
- this phase report and reconciled project coordination documentation.

Some supplementary diagnostics (upstream source inspection, exact-content group discovery, duplicate annotation comparison and selection dry run) were executed as inline commands. They are documented by their procedures and outputs rather than represented as independently tested standalone software. Their current repository status and any separate test additions should be checked before staging.

## 13. Decision register and unresolved limitations

The following methodological decisions should be reconciled with the current decision register rather than assigned new identifiers without checking it:

1. Adopt the observed zero-based closed-event representation and explicit arrival-frame target convention, distinguishing source geometry from project target labels.
2. Reject invalid event geometry, preserve source data and mask ambiguous supervised targets instead of fabricating repairs.
3. Group exact byte-content identities; choose one representative for identical annotation pairs and quarantine both records of conflicting pairs from active supervised development.
4. Treat the supplemental source as a separate positive-only partial-supervision resource; preserve videos without valid annotations as unlabeled candidates.
5. Freeze the version-one 90/10, seed-42 development-only stratified partition and use all official test identities exclusively for final evaluation.
6. Retain the canonical source and derived manifest checksums, document weak reference labels and do not claim visual near-duplicate clearance.

Reservations requiring explicit tracking:

- Instructor approval remains pending as far as the reported evidence establishes; Phase 04 did not implement or train a model.
- The unavailable source member remains excluded and the local release does not establish independently verified published archive hashes.
- Valid geometry and strict decoding do not guarantee label correctness/completeness. The duplicate inconsistencies demonstrate real annotation disagreement.
- Exact file grouping does not detect recoded, cropped, partial or semantically duplicated scenes. No perceptual matching campaign was conducted.
- The supplemental loss, first-frame treatment, invalid-region mask, mask precedence, exact target encoding and associated synthetic tests are pending preprocessing implementation.
- The nominal frame imbalance was measured on the official source collections; final weighted class statistics and sampling must use effective targets in the training partition only.
- Reference-based negative examples, especially videos with no valid annotations, may include missing positives. This is retained as a limitation and candidate sensitivity analysis, not a verified-negative guarantee.
- The primary bounded one-to-one event evaluator and any official metric compatibility protocol remain to be implemented and verified.
- GPU environment, model architecture, resource-efficient preprocessing, storage quota for any future cache and license/redistribution review remain open under their respective phases.
- The test descriptive distributions are known, but no model-based test result has been produced; discipline is needed to keep test data out of later selection.
- No new Phase 04 synthetic unit-test suite results or independent visual inspection of generated charts were supplied. The closure should confirm reproducibility of the split and review the figures.

## 14. Completion criteria and next steps

| Activity | Observed state |
| --- | --- |
| 04.1 Annotation schema inspection | Completed |
| 04.2 Frame-count consistency | Completed, all 5,916 available videos match |
| 04.3 Temporal indexing and evaluator analysis | Completed with evaluation caveats |
| 04.4 Interval anomaly audit | Completed; 114 invalid entries documented |
| 04.5 Transition distribution | Completed |
| 04.6 Gradual duration analysis | Completed |
| 04.7 Nominal class imbalance | Completed |
| 04.8 Supplemental supervision semantics | Analyzed; partial-label implementation pending |
| 04.9 Exact content and duplicate annotation analysis | Completed with near-duplicate reservation |
| 04.10 Supervision and candidate policy | Configured; candidate selection validated; target masks not implemented |
| 04.11 Deterministic stratified split | Generated and initial checks passed |
| 04.12 Statistical visualizations | Five figures generated in two formats; file types and hashes verified |
| 04.13 Phase report | Prepared; import and checksum verification pending |
| 04.14 Final validations and Git closure | Pending |

The substantive Phase 04 objectives are met with documented data-quality and method reservations. Before formal closure, import this report into `docs/phases/`, check its digest, review the new repository files and documentation status, verify a repeat split generation and the external manifest checksums, and preserve the previous project checkpoint and prior phase reports. Do not stage the external video sources, extracted files, annotation copies or generated audit payloads. Stage only intentional source, configuration and documentation changes.

The next phase must follow the actual repository roadmap and the unresolved instructor-approval gate. The development split now provides a stable input for later environment setup, preprocessing, target and mask implementation, model design, training and evaluation. No final architecture choice, performance claim or experiment has been completed by this phase.

---

**Evidence basis:** Phase 03 acquisition report and user-supplied cluster terminal outputs from December 20–21, 2026, including local official source inspection, frame count and interval audits, distribution profiles, duplicate diagnostics, split generation receipts and visualization generation receipts. The author executed the remote procedures; this report summarizes the supplied evidence and does not claim independent access to the remote dataset or execution of the reported commands by the report writer.
