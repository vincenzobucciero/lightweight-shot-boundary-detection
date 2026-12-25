# Phase 16 - Error Analysis

**Status:** COMPLETED WITH RESERVATIONS

**Date:** 2026-12-25

## 1. Objective and frozen scope

Post-hoc descriptive analysis of the archived Phase 14 official benchmark. All 500 videos, 3,241,806 decoded frames and 7,204 valid reference events (4,903 hard, 2,301 gradual) remain included. Five invalid annotation intervals remain excluded. Every archived per-video and aggregate count was reproduced by the diagnostic runner. No new model inference, retraining, threshold search, reference relabeling or test-based model selection was performed. Phase 13 remains deferred.

## 2. Error counts by method and type

| Method | Type | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| B01 | hard_cut | 3860 | 2918 | 1043 | 0.5695 | 0.7873 | 0.6609 |
| B01 | gradual_transition | 0 | 0 | 2301 | 0.0000 | 0.0000 | 0.0000 |
| B02 | hard_cut | 4454 | 3592 | 449 | 0.5536 | 0.9084 | 0.6879 |
| B02 | gradual_transition | 1468 | 862 | 833 | 0.6300 | 0.6380 | 0.6340 |
| M01 | hard_cut | 4180 | 1411 | 723 | 0.7476 | 0.8525 | 0.7966 |
| M01 | gradual_transition | 1599 | 1283 | 702 | 0.5548 | 0.6949 | 0.6170 |

B01 is the selected hard-cut-only PySceneDetect deployment; its gradual recall is zero by design. M01 reduces hard false positives by 2,181 (60.7%) relative to B02, at the cost of 274 additional missed hard cuts. It matches 131 more gradual references, but produces 421 more gradual false positives. Therefore its gradual F1 remains slightly below B02 despite better gradual recall.

## 3. Paired reference detection

| Type | Both detected | M01 only | B02 only | Neither |
|---|---:|---:|---:|---:|
| hard_cut | 4124 | 56 | 330 | 393 |
| gradual_transition | 1152 | 447 | 316 | 386 |

Pairing reuses deterministic maximum-cardinality one-to-one inclusive-overlap matching. Alternative equally valid maximum matchings could change individual reference identities, not the archived aggregate counts.

## 4. Gradual transition duration

Duration is end minus begin in decoded-frame coordinates, not seconds. Each cell below represents matched references / eligible references (recall).

| Duration | References | B01 | B02 | M01 |
|---|---:|---:|---:|---:|
| 2-5 | 353 | 0/353 (0.00%) | 111/353 (31.44%) | 232/353 (65.72%) |
| 6-15 | 904 | 0/904 (0.00%) | 657/904 (72.68%) | 662/904 (73.23%) |
| 16-30 | 816 | 0/816 (0.00%) | 598/816 (73.28%) | 595/816 (72.92%) |
| 31-60 | 208 | 0/208 (0.00%) | 98/208 (47.12%) | 105/208 (50.48%) |
| 61+ | 20 | 0/20 (0.00%) | 4/20 (20.00%) | 5/20 (25.00%) |

In the 2-5-frame bin M01 recall is 65.72% versus 31.44% for B02, a 34.28 percentage-point advantage and 121 additional matched references. This accounts for 121 of the 131 net additional gradual matches. Results for the longest bin are uncertain because it contains only 20 references.

## 5. Geometry of unmatched events

Categories are mutually exclusive descriptive proxies, applied in order: same-type overlap but unmatched by one-to-one matching, opposite-type overlap, near without overlap (endpoint separation at most five frames), distant without overlap, no opposite-side events. They do not change correctness criteria or establish visual causes.

| Method | Type | Error | Same-type overlap | Opposite-type overlap | Near | Distant | No events |
|---|---|---|---:|---:|---:|---:|---:|
| B01 | hard_cut | FP | 0 | 447 | 61 | 1758 | 652 |
| B01 | hard_cut | FN | 4 | 0 | 126 | 911 | 2 |
| B01 | gradual_transition | FP | 0 | 0 | 0 | 0 | 0 |
| B01 | gradual_transition | FN | 0 | 462 | 91 | 1501 | 247 |
| B02 | hard_cut | FP | 0 | 514 | 60 | 2446 | 572 |
| B02 | hard_cut | FN | 3 | 39 | 76 | 331 | 0 |
| B02 | gradual_transition | FP | 92 | 33 | 41 | 603 | 93 |
| B02 | gradual_transition | FN | 7 | 391 | 37 | 378 | 20 |
| M01 | hard_cut | FP | 0 | 71 | 12 | 1142 | 186 |
| M01 | hard_cut | FN | 0 | 108 | 51 | 564 | 0 |
| M01 | gradual_transition | FP | 56 | 82 | 37 | 933 | 175 |
| M01 | gradual_transition | FN | 61 | 54 | 15 | 560 | 12 |

Of M01's 2,694 typed false positives, 2,075 (77.0%) are distant and 361 (13.4%) occur with no reference events in the video. Boundary shifts alone cannot account for most unmatched predictions under these categories.

## 6. Localization conditional on successful typed matches

All offsets are in frames; IoU uses closed inclusive interval coordinates.

| Method | Type | Matched pairs | Mean signed start offset | Mean absolute start error | Mean absolute end error | Mean IoU |
|---|---|---:|---:|---:|---:|---:|
| B01 | hard_cut | 3860 | -0.0018 | 0.0065 | 0.0065 | 0.9957 |
| B01 | gradual_transition | 0 | N/A | N/A | N/A | N/A |
| B02 | hard_cut | 4454 | 0.0013 | 0.0022 | 0.0022 | 0.9985 |
| B02 | gradual_transition | 1468 | 6.5232 | 6.6499 | 6.7514 | 0.2935 |
| M01 | hard_cut | 4180 | 0.0002 | 0.0007 | 0.0007 | 0.9995 |
| M01 | gradual_transition | 1599 | 0.7555 | 2.9156 | 3.3290 | 0.7145 |

M01's matched gradual intervals have higher mean IoU and smaller mean absolute endpoint errors than B02's respective matched intervals. This is conditional on successful matches, and the methods' matched sets differ; it is not a paired improvement estimate over identical reference events. B01 gradual localization is not applicable.

## 7. Video-level comparison

| Method | Defined F1 videos | Undefined F1 | Mean typed F1 | Median typed F1 | FP on zero-reference videos |
|---|---:|---:|---:|---:|---:|
| B01 | 417 | 83 | 0.3240 | 0.1739 | 652 |
| B02 | 416 | 84 | 0.5169 | 0.6154 | 665 |
| M01 | 408 | 92 | 0.5641 | 0.6667 | 361 |

Among the 391 videos with defined F1 for both B02 and M01, M01 has higher F1 in 173, B02 in 121, and 97 tie. The other 109 have undefined F1 for at least one method (no reference and no predictions); they remain included in the official pooled benchmark. There are 158 zero-reference videos.

## 8. Qualitative review of six preselected windows

All six contact sheets (214 frame visits across three videos) were inspected with AI assistance. The cases are the first deterministic instances for the specified disagreement/error categories, not a random representative sample. Images use display thumbnails, original decoded indices and no audio. The review is not an independent annotation exercise; only descriptive observations and plausible interpretations are recorded.

### B02_only_gradual_transition

Video t0000, review window [4011,4061].

The illustrated eyes, pink paper and pencil/hand remain recognizable across a sharp darkening around frame 4027 and gradual recovery through the annotated interval.

Fade versus illumination ambiguity is plausible, but the editing or acquisition cause cannot be established. B02's matched [4034,4037] only covers part of reference [4026,4046] (closed IoU 4/21); B01 and B02 also output a hard cut [4026,4027]. M01 emits no event in the window.

### B02_only_hard_cut

Video t0003, review window [419,450].

The skateboarder's legs and ramp change abruptly to a concrete-wall/trees view at 434/435; both views have a similar palette and circular dark framing.

Abrupt framing change within a visually similar moving scene is a plausible challenge, not a proven causal failure. B01 and B02 match the exact reference [434,435]; M01 does not.

### M01_distant_FP_gradual_transition

Video t0000, review window [0,31].

Black initial frame followed by a progressively brightening title card.

M01 [1,16] and B02 [7,9] resemble an opening fade-in. There is no reference in the review window. Start-of-video annotation conventions may matter, but the unmatched M01 event remains a false positive under the frozen protocol.

### M01_distant_FP_hard_cut

Video t0000, review window [735,766].

A text overlay progressively disappears and an underlying drawing becomes visible; there is a pronounced change around 750/751.

All three methods detect [750,751]; B02 additionally detects [746,747]. No reference is present in the window. An overlay or dissolve-like change is plausible rather than an isolated hard cut. The thumbnail evidence does not establish an annotation error.

### M01_only_gradual_transition

Video t0003, review window [626,660].

Skateboard/ramp views visibly superimpose around frames 642-643, consistent with a short dissolve.

M01 matches reference [641,645] with [637,645], beginning four frames early and ending exactly (closed IoU 5/9). B02 emits hard cut [642,643], an opposite-type detection; B01 emits none.

### M01_only_hard_cut

Video t0004, review window [99,130].

A logo on black through 114 changes to bright white at 115-116, then another black-background title/logo appears at 117.

M01 matches both hard cuts [114,115] and [116,117]. B01 detects the first and B02 the second. 'M01 only' refers to the first anchor relative to B02, not to B01. One example of closely spaced cuts around a bright flash does not establish general robustness.

## 9. Limitations and future work

- No claim of statistical significance or causal attribution to individual architectural components. Additional ablations remain deferred.
- Motion, scene similarity, overlays, lighting changes and brief flashes are plausible challenges illustrated by the contact sheets, not systematically annotated categories.
- The fixed overlap protocol can reward partial interval matches; conditional localization and event recall answer different questions.
- Diagnose gradual false positives and hard-cut misses with independently specified development-only analyses, potentially including motion/illumination stratification, imbalance ablations and temporal event-shape modeling.
- Any later model changes require new development-only selection and an appropriately independent final evaluation; no test-based threshold or architectural changes follow this review.

## 10. Evidence and reproducibility

- Diagnostic summary SHA-256: `687d70cdbf25ab4bf966b092e042a4f8a89210eabf83f9d3c964175fdda23ee5`.
- Contact-sheet ZIP SHA-256: `f5ee0208d95139aa20dfca46974a061ded3a1a27be3ef260ae3f7099ecb2720a`.
- Evidence: [summary](../evidence/phase16/summary.json), [per-video statistics](../evidence/phase16/per_video.csv), [review metadata](../evidence/phase16/review_metadata.json), [visual observations](../evidence/phase16/visual_observations.json).
- Figures: [error counts](../evidence/phase16/errors_by_type.png), [gradual duration recall](../evidence/phase16/gradual_duration_recall.png), [paired outcomes](../evidence/phase16/paired_reference_outcomes.png), [case timelines](../evidence/phase16/case_timelines.png).
- Raw unmatched-event JSONL and source-frame contact sheets remain in the local evaluation logs with pinned checksums. No source frames are added to Git.
- See [execution provenance](../evidence/phase16/execution_provenance.json) and [regression output](../evidence/phase16/regression.txt).

## 11. Completion

Phase 16 is completed with reservations: aggregate errors and six observed examples are documented, but visual causes and generalization are not established. Phase 17 - Reproducibility and Final Validation remains pending. Model/checkpoint and official benchmark settings remain unchanged.
