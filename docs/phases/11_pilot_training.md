# Phase 11 - Pilot Training

Status: COMPLETED WITH RESERVATIONS (2026-12-22).

The same stratified development-only selection was used for both pilots:
96 training videos (400418 core frames, 3101 windows) and 24 validation
videos (175162 core frames, 1348 windows). Each run started from scratch
with seed 42, batch size 16, FP32, AdamW 0.0003, constant schedule,
three epochs and 582 updates. The gradual positive weight alone changed
from 7.52284 (v1) to 56.59316 (v2); hard weight remained 14.19249.

| Diagnostic (final epoch or checkpoint) | Pilot v1 | Pilot v2 |
|---|---:|---:|
| Hard frame AP | 0.882827 | 0.079058 |
| Gradual frame AP | 0.025579 | 0.014252 |
| Best hard frame F1 (retrospective sweep) | 0.866299 | 0.144151 |
| Best gradual frame F1 (retrospective sweep) | 0.058815 | 0.028258 |
| Training throughput (core frames/s) | 2481.75 | 2527.25 |
| Peak allocated GPU memory (MiB) | 6286.59 | 6286.59 |

Both AP scores favor v1. V2 weighted losses cannot be compared directly to
v1. Gradual performance remains weak even with threshold sweeps; pilot
threshold optima are exploratory, not final event thresholds or unbiased test
performance. Retain v1 weights without claiming architecture superiority.

## Selected full run

The project author approved eight full-development epochs within a 24-hour
walltime budget, from scratch, batch size 16 and the pilot-v1 optimizer and
loss. Primary training: 3273 videos / 162717 windows, validation: 364 videos /
18049 windows per epoch. Supplemental and official test data remain excluded.
The 15-epoch full_v1 configuration is an unexecuted draft; the actual run uses
full_24h_v1. Estimated time from pilot throughput is about 21 hours for eight
epochs; full-data decoding and job behavior can differ. Slurm job 36684 was
launched; final loss, checkpoint selection, event metrics and benchmark
remain pending. Instructor approval is not established.

Evidence: [v1 history](../evidence/phase11/pilot_v1_history.json),
[v1 thresholds](../evidence/phase11/pilot_v1_threshold_diagnostic.json),
[v2 history](../evidence/phase11/pilot_v2_history.json),
[v2 thresholds](../evidence/phase11/pilot_v2_threshold_diagnostic.json).
