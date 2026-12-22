# Phase 09 - Training Pipeline

Status: COMPLETED WITH RESERVATIONS (2026-12-22).

## Implementation

- Strict versioned experiment configuration and checksum-backed v1 architecture.
- Deterministic window membership and video-grouped ordering with resumable cursor.
- Single-GPU FP32, AdamW, constant/cosine schedules, masked BCE, active-channel
  reduction, skip all-masked batches, gradient clipping.
- Independent channel loss sums, supervised counts, frame TP/FP/FN and F1;
  synchronized core-frame throughput and allocated/reserved memory measurements.
- Atomic latest checkpoint and per-epoch snapshots containing model, optimizer,
  scheduler, progress and Python/NumPy/PyTorch/CUDA RNG state. Runtime signatures
  pin configuration, code, dataset manifests and runtime compatibility.
- Slurm launch wrapper and signal-triggered controlled pause.

## Verification

The initial installer and training-plan tests passed; the current full regression
passes 160 tests. Job 36673 performed one real optimizer update, saved a checkpoint
at cursor 4 and paused. Job 36674 restored progress and completed 19 further
updates (20 in total). No uninterrupted-run bitwise comparison was performed.
The all-masked skip is implemented but not exercised in the completed pilots.

A later optional loss-weight override intentionally changes the source signature;
old checkpoints remain inference artifacts, not resume-compatible with that
modified source. No source changes are allowed during the current full run.

Evidence: [regression](../evidence/phase09/regression.txt),
[runtime metadata](../evidence/phase09/smoke_run_metadata.json),
[resume events](../evidence/phase09/smoke_events.jsonl).
