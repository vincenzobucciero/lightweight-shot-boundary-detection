# Phase 19 — Presentation and Demonstration

**Status:** COMPLETED WITH RESERVATIONS

**Date:** 2026-12-26

## Purpose and checkpoint

Phase 19 prepares the scientific presentation and an offline
demonstration of the implemented model. The starting Phase 18 commit is
`4aeec9d2091530b5830f5e35b37aae66067715ec`. The trained epoch-8 candidate, official test outcomes and
all earlier configuration artifacts remain frozen.

## Presentation

- Author-approved English presentation with 14 slides, including
  problem, baselines, dataset, architecture, training, calibration,
  event matching, test results, efficiency, error analysis and limits.
- Planned Italian narration: 14 minutes 10 seconds, excluding the demo;
  within the specified maxima of 15 slides and 15 minutes.
- AI-assisted drafting and manually specified visual structure, with
  native editable diagrams, loss curve and benchmark graphics.
- Native rendered slide review completed. Exported PowerPoint package
  passes ZIP/XML, slide count and scientific content checks; 14/14
  expected title strings found in exported order.
- Export contains 14/14 identifiable timed
  speaker-note parts. A complete separate Italian speaker guide is
  archived regardless of export behavior.
- Timing is planned and not measured by an actual oral rehearsal;
  PowerPoint playback on the exam device is not attested.

Deck SHA256: `1e2768a508e4e60c01713eed62380f173fff7b0b6b57a217ee889eed521b55ba`.

## Separate demonstration

The existing Phase 17 validation-only replay is reused, not rerun.
The user packaged and transferred the exact verified original to a local
computer; all five archive members were checked against Phase 17 evidence.
The 1128-frame silent H.264 recording plays at fixed 25 fps (45.12 s);
original variable-rate timestamps are not represented. The probability
plot and event JSON are included in the external package.

The run took 3.434615 seconds on one V100 and reproduced archived
probabilities with zero maximum absolute error, and identical event
coordinates. It has 19 hard predictions, 17 TP and 2 FP; 10 hard and 2
gradual reference events were missed. The two gradual probabilities
above 0.70 are isolated and do not produce a valid gradual event.
This predetermined illustration is not an independent benchmark or
general-purpose live inference application. The original, frozen
summary is referenced from Phase 17.

Demo archive SHA256: `4c7fbd1ad20a6e88dee64e15c7ff1bb686c6d2f16497897b564a715060870801`.

Keep the video archive privately outside Git and retain its recovery
path. The guide documents offline playback, thresholds and a short
Italian narration.

## Preparation and final scientific boundaries

The technical question guide covers the independent logits, masked BCE,
inverted residual encoder, receptive field, temporal reconstruction,
data split, calibration, one-to-one matching, throughput and limitations.
The author should rehearse on the intended presentation device before
the actual oral examination. No examination or assessed rehearsal is
claimed. Phase 13 additional ablations remain deferred, with a single
training seed and protocol-specific conclusions.

No new training, test inference, threshold optimization, changes to
the selected weights or changes to earlier phase reports were performed.
No repository remote or public redistribution has been configured.

## Deliverables and status

- [PowerPoint](../../reports/presentation/lightweight_sbd_presentation.pptx)
- [Speaker notes](../../reports/presentation/speaker_notes.md)
- [Demo guide](../../reports/presentation/README.md)
- [Technical questions](../../reports/presentation/technical_questions.md)
- [Final evidence manifest](../evidence/phase19/manifest.json)

The essential planned deliverables are consolidated with reservations.
The final Git commit is created separately after review.
