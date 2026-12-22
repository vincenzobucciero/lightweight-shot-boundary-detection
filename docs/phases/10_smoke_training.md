# Phase 10 - Smoke Training

Status: COMPLETED WITH RESERVATIONS (2026-12-22).

Smoke v1: three training videos (593 frames, six windows), two validation videos
(1281 frames, eleven windows), batch size four, 10 epochs, 20 updates.
The first optimizer update was interrupted deliberately and restored (Phase 09).

| Epoch | Training weighted BCE | Validation weighted BCE |
|---:|---:|---:|
| 1 | 0.285619 | 0.661237 |
| 4 | 0.274005 | 0.491222 |
| 10 | 0.178509 | 0.557671 |

Both training-channel F1 values at 0.5 remained zero. A separate fixed-batch
experiment trained from scratch on the same six training windows for 200
updates, excluding validation and official test data. After 20 updates,
both frame F1 values reached 1.0 (3 hard and 7 gradual positive frames;
zero FP/FN). Loss fell from 0.325789 to 0.000145.

This proves the workflow can fit the controlled batch, not that it generalizes.
Its weights were not reused for pilots or full training.

Evidence: [smoke history](../evidence/phase10/smoke_history.json),
[fixed-batch log](../evidence/phase10/overfit_validation.log).
