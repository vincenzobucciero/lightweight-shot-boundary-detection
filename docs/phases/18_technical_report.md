# Phase 18 - Technical Report

**Status:** COMPLETED WITH RESERVATIONS

**Date:** 2026-12-26

## 1. Scope and provenance

The objective was to produce the final scientific and technical manuscript
using the completed implementation and the frozen experimental evidence.

The source repository checkpoint is
`a7aac270f704c1860bd9954bfde0534807395148`. The exported Git archive had SHA-256
`a1174c35b74baa1993fc80ff8634ffdb03ac804fd3f93bdb067b103806783d1d`.

The author accepted the manuscript in conversation on 2026-12-26. The English
A4 report uses the project identity and conventional scientific structure;
no institution-specific template was supplied. AI-assisted drafting is
disclosed in the manuscript. This acceptance does not imply external peer
review or separate instructor approval of the manuscript.

## 2. Deliverables

- [Compiled technical report](../../reports/technical_report/lightweight_sbd_technical_report.pdf): 16 pages.
- [Editable LaTeX source](../../reports/technical_report/main.tex) and
  [build instructions](../../reports/technical_report/README.md).
- [Figure generation script](../../reports/technical_report/generate_figures.py)
  and [archived figure data](../../reports/technical_report/data/figure_data.json).
- [Integrity and provenance manifest](../evidence/phase18/manifest.json).

The manuscript covers the multimedia context, related work, data preparation,
independent spatial-temporal model, temporal geometry, objective, training,
common event evaluation, results, computational efficiency, diagnostics,
reproducibility, limitations and references.

## 3. Evidence and scientific qualification

The accepted report preserves the 183474-parameter v1 model, the selected
epoch-8 checkpoint, the validation-only calibration, and the official
500-video benchmark. M01 achieved 73.73% typed micro F1 and 79.66% hard-cut F1;
B02 retained higher gradual-transition F1 (63.40% versus 61.70% for M01).
Repeated development timing measured M01 at 2784.97 FPS and B02 at
1846.33 FPS on the V100 under the frozen deployment settings.

The report distinguishes development selection from test measurement,
analytical MACs from measured performance, and parameter counts from
operational memory. The one full training seed, deferred architectural
ablations, local dataset/version and annotation limitations, resource
measurement caveats, and partial reproducibility scope are preserved.

## 4. Validation

- The exported Git checkpoint and original archived evidence were used.
- LaTeX compilation completed successfully; 16 A4 pages were rendered for
  visual inspection. Tables, figures and cross-references were checked.
- The PDF and seven editable-source files are checksum-pinned in the manifest.
- The documentation update synchronizes all 20 roadmap overview entries
  with the authoritative status table, corrects stale current-position and
  final-evaluation claims, and adds decisions D110-D111.
- No new experimental runs, checkpoint changes, model-selection changes,
  test-based optimization, or historical phase report modifications were made.

The Phase 17 regression and replay results remain the applicable software
validation evidence; Phase 18 introduced no changes to scientific code.

## 5. Closure and next phase

Phase 18 is completed with reservations inherited from the experimental
scope. The next phase is Phase 19 - Presentation and Demonstration. Use the
accepted manuscript and verified Phase 17 demonstration as source material.
Do not rerun or retune the official test for presentation preparation.
