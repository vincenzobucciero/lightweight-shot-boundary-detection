# Phase 08 — Model Testing

**Project:** Lightweight Shot Boundary Detection

**Author:** Vincenzo Bucciero

**Date:** 2026-12-22

**Starting checkpoint:** `00ca64123eddc0e4071279202432ea67db22e710`

## 1. Objective and scope

Following the author's decision to prioritize practical training
readiness, this phase focuses on essential integration tests.
The component-level checks completed in Phase 07 were not
unnecessarily repeated.

No full training or official test evaluation was authorized
or performed. Instructor approval remains pending.

## 2. Environment integration

The existing sbd-torch environment was extended with
opencv-python-headless 4.12.0.88 without dependency upgrades.

Python 3.10.22, NumPy 2.2.6 and PyTorch 2.14.1+cu126
were preserved.

FFmpeg and FFprobe 9.0.2 are reused as explicit executable
paths from the existing sbd-ml environment.

Dependency validation, multimedia executable checks and
OpenCV/NumPy/PyTorch interoperability passed.

## 3. Real-data integration

Slurm job 36669 completed on gn01.e4.cluster using
an NVIDIA Tesla V100-SXM2-32GB.

Five development videos were selected deterministically
using seed 42, without accessing the official test set.

| Measurement | Training | Validation |
|---|---:|---:|
| Videos | 3 | 2 |
| Decoded frames | 593 | 1281 |
| Windows | 6 | 11 |
| Batches | 2 | 3 |
| Backward passes | 2 | 0 |
| Hard supervised positives | 3 | 27 |
| Gradual supervised positives | 7 | 10 |
| Hard supervised negatives | 587 | 1252 |
| Gradual supervised negatives | 583 | 1269 |
| Peak allocated CUDA memory (MiB) | 1573.284 | 332.052 |

Batch size was four, with final partial batches preserved.

The tests verified window membership, unique sample identity,
real-core coverage, global indices, label counts, supervision
masks, finite logits, finite losses and valid gradients.

No optimizer update was performed. Model state was verified
unchanged. The loss values are untrained-model diagnostics,
not detection performance measurements.

## 4. Real-video temporal equivalence

A complete validation video containing 1128 frames was
processed both as a complete sequence and through the
operational temporal windows.

Maximum absolute logit difference: 0.0.

This confirms numerical equivalence for the tested video
and model configuration, not every possible real video.

## 5. Checkpoint restoration

A temporary checkpoint containing the model state dictionary
and architecture digest was serialized and restored.

- Checkpoint size: 762985 bytes.
- Strict parameter restoration: PASS.
- Parameter equality: PASS.
- Maximum absolute logit error: 0.0.

Optimizer, scheduler, sampler and full training-resume
state remain part of the subsequent training pipeline.

## 6. Reproducibility

Persistent implementation:

- environments/extend_sbd_torch_preprocessing.sh
- environments/sbd-torch-phase08-pip-inventory.txt
- scripts/training/validate_real_model.py
- slurm/training/validate_real_model.sbatch

Evidence:

- docs/evidence/phase08/real_model_validation_36669.json
- SHA-256: a80997e97eadb092f5b44eb9c54c88b5867c84c30205fe950bd7a1597a7278b6

Existing repository regression: 148/148 tests passed.

## 7. Conclusion and reservations

Phase 08 is complete with reservations.

The implemented model works with the actual ClipShots
development pipeline on the reference GPU. The limited
real-data integration and model checkpoint tests passed.

The five-video sample is not a comprehensive accuracy
evaluation or a throughput benchmark. Additional training
pipeline correctness, optimizer-based updates, reproducible
resume, batch-size selection and sustained GPU utilization
must be established in Phases 09–11.

The next phase is Phase 09 — Training Pipeline.
