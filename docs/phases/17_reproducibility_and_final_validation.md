# Phase 17 - Reproducibility and Final Validation

**Status:** COMPLETED WITH RESERVATIONS

**Date:** 2026-12-26

## 1. Objective and scope

The completed implementation and archived experiments were checked without retraining,
test-based tuning or additional official-test inference. Starting checkpoint: `fac9ad3702551a811614c772eed1f09d6a5fada6`.
The Phase 16 results, baseline settings, training configuration and selected epoch-8
checkpoint are unchanged. The earlier baseline project remains at
`94c8715ce34d022482e9e1f4ffc0dbf2e96dda90` with a clean working tree.

## 2. Source, data and experimental integrity

| Validation | Result |
|---|---|
| Phase 16 tracked snapshot | 271 files checked |
| Python source syntax | 90 files |
| Shell syntax | 23 files |
| Canonical and split manifest identities | 5,917 |
| Active video paths | 5,889 |
| Indexed training / validation / supplemental windows | 162,725 / 18,049 / 45,688 |
| Full training history | 8 epochs, 81,360 updates |
| Automated unit tests | 195 / 195 |
| Production/reference decoding equivalence | 1,620 / 1,620 |
| Official metrics | Recomputed 1,500 method/video records from the archives |
| Phase 15 efficiency arithmetic | Verified, no new timing |
| Phase 16 diagnostics | Reproduced from archived predictions and references |

Initial CPU validation failed because the new audit incorrectly used the split manifest's
`source_split` key to identify the canonical records. The canonical schema uses
`split`. Correcting only those identity keys resolved the issue. No manifest contents,
model parameters or benchmark settings were altered.

The recurring gzip CRC diagnostic was isolated by running the intentional corrupt-gzip
negative test. See [negative control](../evidence/phase17/audit/gzip_negative_control.txt).
The 195-test suite passed; this message is not evidence that the actual ClipShots archive
is corrupt.

## 3. Environment validation

| Environment | Python | pip check exit code |
|---|---|---:|
| sbd-ml | Python 3.10.22 | 0 |
| sbd-torch | Python 3.10.22 | 0 |
| sbd-transnet-gpu | Python 3.10.22 | 0 |

The existing installations, archived signatures, decoder binaries and package inventories
were checked. A nonzero pip check, if present, is documented in the archived environment
snapshot; pip's dependency check does not establish a clean rebuild. No packages or drivers
were changed in Phase 17. See the [full inventory](../evidence/phase17/audit/environments.json).

## 4. Frozen detector demonstration

GPU job `37514` ran the selected model on the predetermined Phase 08 validation video
`z6sDFFmSosetVMI1Jn4NVQ__.mp4`, using exactly 1,128 decoded frames. It was not selected using
official-test predictions. The model was loaded with strict state-dictionary verification,
and only the existing frozen thresholds (.9 hard, .7 gradual, merge gap 2) were used.

| Check | Result |
|---|---|
| Checkpoint | Epoch 8, original checksum |
| Probability reconstruction error vs archived validation output | **0.0** |
| Decoded event coordinates match archive | Yes |
| Predicted events | 19 |
| Valid reference events | 29 |
| Encoded demo | 1128 frames, h264, silent, 25 fps |
| Scope | Validation only |

| Type | TP | FP | FN |
|---|---:|---:|---:|
| gradual_transition | 0 | 0 | 2 |
| hard_cut | 17 | 2 | 10 |

The frame-indexed MP4 and timeline illustrate how the final detector produces independent
probabilities and typed transition intervals. This is a fixed single-video demonstration,
not an independent accuracy or latency estimate. The source video and rendered MP4 remain
in authorized local storage. The probability timeline and event coordinates are archived.

![Validation probability timeline](../evidence/phase17/demo/probability_timeline.png)

## 5. Reproducibility release

The [reproducibility guide](../REPRODUCIBILITY.md) documents the environment and data layout,
software checks, demonstration invocation, archival audit replay and optional historical
training reproduction. The [external recovery inventory](../evidence/phase17/recovery_manifest.json)
records artifact paths and hashes. The selected checkpoint remains outside Git and must be
preserved separately. Git alone does not include the dataset, pretrained baseline or raw logs.

- CPU audit job: `37513`; summary SHA-256 `de3387cf818b39b72ce649b5d5c47e01ca2ffac684b16e94d1cc742385fed0b8`.
- GPU demo summary SHA-256: `25624f23e2e46dd9dacf3e918145ba2069514960ef45a1bb9d84d70934b98cec`.
- [Audit summary](../evidence/phase17/audit/summary.json) and
  [demo summary](../evidence/phase17/demo/summary.json).
- [Provenance](../evidence/phase17/execution_provenance.json).

## 6. Reservations and completion

The main code and previously completed experiments are traceable, all critical automated
checks pass, and the demonstration procedure was executed. Reproducibility remains
conditional on the preserved dataset and software/hardware artifacts. Full training
reproduction, fresh environment installation, complete video payload rehash, additional
ablations and new official-test inference were deliberately not performed. Earlier limits
on dataset annotations, timing and qualitative review continue to apply.

Phase 17 is complete with reservations. Phase 18 (Technical Report) and Phase 19
(Presentation and Demonstration) remain pending.
