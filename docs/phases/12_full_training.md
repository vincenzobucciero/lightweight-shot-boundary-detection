# Phase 12 - Full Training

Status: COMPLETED WITH RESERVATIONS (2026-12-23).

## Execution and resource observations

The authorized full_24h_v1 experiment trained the 183474-parameter
v1 spatial CNN and noncausal TCN from scratch using the primary
development training split (3273 videos) and complete validation
split (364 videos). Supplemental data were disabled. Inputs were
64 x 36 RGB, 256-position windows with 131-position core and
63/62 context. Eight FP32 epochs, batch size 16, AdamW 0.0003,
constant schedule and original square-root positive weights
(14.19249 hard, 7.52284 gradual) were used.

Job 36684 completed eight epochs and 81360 optimizer updates:
10170 training batches and 1129 validation batches per epoch.
Eight windows without effective supervision were excluded from
training (162717 selected of 162725 indexed windows); the
selected cores contain 21107237 frames per epoch, 1048 fewer
than the full training frame inventory. Validation preserves 18049
windows and 2341034 frames. Independent event timestamps give
21.692 hours from start to completion (24-hour request).
Slurm accounting is disabled; these timestamps do not include
queue waiting or all scheduler overhead.

Final-epoch training throughput: 2394.15 core frames/s;
validation: 2487.53 core frames/s. Training peak allocated
memory: 6286.59 MiB; peak reserved: 6872.00 MiB.
These are measured training diagnostics, not standalone
inference-efficiency benchmark results. Training snapshots and
the latest complete state remain on the cluster outside Git.

## Epoch history

| Epoch | Train weighted BCE | Val weighted BCE | Train hard F1 | Train gradual F1 | Val hard F1 | Val gradual F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.152632 | 0.173178 | 0.7224 | 0.3148 | 0.7183 | 0.2490 |
| 2 | 0.115067 | 0.117889 | 0.7697 | 0.4202 | 0.7332 | 0.3957 |
| 3 | 0.098151 | 0.100156 | 0.7887 | 0.4810 | 0.7516 | 0.4351 |
| 4 | 0.088434 | 0.107895 | 0.7980 | 0.5119 | 0.8098 | 0.4233 |
| 5 | 0.081941 | 0.079915 | 0.8053 | 0.5341 | 0.7119 | 0.5060 |
| 6 | 0.076623 | 0.078209 | 0.8089 | 0.5449 | 0.7877 | 0.4969 |
| 7 | 0.072878 | 0.078803 | 0.8126 | 0.5603 | 0.7537 | 0.4002 |
| 8 | 0.069713 | 0.098810 | 0.8163 | 0.5702 | 0.8109 | 0.5096 |

Frame F1 in this table uses the fixed threshold 0.5 and masked
supervision. It is not the event metric used for model selection.

![Training and validation curves](../evidence/phase12/training_curves.png)

## Validation-only event calibration

Epoch 6 was chosen as the minimum-validation-loss candidate,
epoch 8 as the strongest fixed-threshold validation frame-F1
candidate. The comparison is restricted to these two checkpoints,
not an exhaustive checkpoint search. GPU job 36806 decoded the
validation split once and captured both models' stitched
probabilities with exactly one core output per real frame.
Capture elapsed time: 979.52 seconds, peak allocated
memory 1286.75 MiB (Tesla V100-SXM2-32GB). CPU job 36814 evaluated
300 combinations per checkpoint (600 total). Completion markers
and checksums were verified; scheduler accounting is unavailable
and CPU job elapsed time is not asserted.

The original postprocessing rules were retained. Hard threshold
candidates were 0.1 through 0.9 and 0.95; gradual candidates
were 0.05 and 0.1 through 0.9. Merge gaps were 0, 1, 2.
The first frame is excluded; hard runs use their earliest
maximum-probability peak. Gradual groups require at least two
arrival positions, can merge gaps, and split at hard peaks.
Hard events take precedence. Video intervals are zero-based closed.

Matching is maximum-cardinality one-to-one inclusive overlap,
separately per transition type. A shared endpoint qualifies;
for hard cuts this permits an adjacent arrival frame. This
convention is deliberately explicit and is more permissive than
exact endpoint or IoU matching. It is not the original ClipShots
non-one-to-one evaluator. One invalid reference was excluded;
all predicted events count, including predictions near invalid
annotations. There were 14811 valid references (12186 hard,
2625 gradual). Per-type counts are micro-aggregated over videos;
the arithmetic mean of the two event F1 scores selects the
combination, with deterministic tie breaking. The type-agnostic
metric uses independent one-to-one matching without type.

| Candidate | Hard threshold | Gradual threshold | Merge gap | Hard F1 | Gradual F1 | Macro F1 | Typed micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Epoch 6 calibrated | 0.9 | 0.8 | 2 | 0.850762 | 0.591441 | 0.721102 | 0.807427 |
| Epoch 8 default | 0.5 | 0.5 | 0 | 0.815387 | 0.515021 | 0.665204 | 0.760202 |
| Epoch 8 calibrated | 0.9 | 0.7 | 2 | 0.857668 | 0.587747 | 0.722708 | 0.811265 |

## Selected trained candidate

Epoch 8, hard threshold 0.9, gradual threshold 0.7, maximum
merge gap 2; 183474 trainable parameters. The selected checkpoint
SHA-256 is `7a249cf2980f33fe6a71a1726b146b9cf3d6f1575633eca2b48724a6b2d7ce4e`. The [trained candidate descriptor](../../configs/model/lightweight_sbd_trained_v1.json)
pins checkpoint, architecture, calibration and applied postprocessing.
The original architecture and training artifacts are unchanged.

| Event category | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Hard cut | 10958 | 2409 | 1228 | 0.819780 | 0.899229 | 0.857668 |
| Gradual | 1559 | 1121 | 1066 | 0.581716 | 0.593905 | 0.587747 |
| All typed (micro) | 12517 | 3530 | 2294 | 0.780021 | 0.845115 | 0.811265 |
| Type agnostic (micro) | 12837 | 3210 | 1974 | 0.799963 | 0.866721 | 0.832005 |

Compared with epoch 8 defaults, macro event F1 rose by
0.0575 absolute points on the 0-1 scale, and typed FP fell
from 7201 to 3530, with lower recall. Epoch 8 wins only narrowly
over epoch 6. The chosen gap is the upper edge of the tested
grid and no global optimum is asserted. Gradual detection
remains substantially weaker than hard-cut detection.

## Reproducibility and interpretation

Full regression: 170/170 tests passed; the production decoder
matched the Phase 06 reference on 1620 synthetic parameter cases.
The [selection evidence](../evidence/phase12/selection.json),
[complete grid](../evidence/phase12/grid_results.json),
[capture metadata](../evidence/phase12/capture_metadata.json),
[checkpoint hashes](../evidence/phase12/checkpoint_sha256.txt),
[full history](../evidence/phase12/full_history.json),
and [completion metadata](../evidence/phase12/completion.json)
are preserved. Raw per-video outputs and probability archives
stay under logs/evaluation/full_24h_v1_validation; their hashes
are retained in the evidence. No checkpoint binaries enter Git.

The selection used the same validation split for model and
threshold selection, so scores are not unbiased test estimates.
No claim of superiority over established methods is justified
yet. Full reproducibility remains conditional on runtime and
original data/code signatures. New evaluation modules expand
the training script's whole-source signature: a future exact
resume of this completed run would require its original source
inventory, not the expanded checkout. Inference uses the
original trained architecture and verified weights.

Instructor approval remains pending. Official test inference is
not authorized here and remains excluded until the common
benchmark protocol and baseline settings are frozen. Phase 13
additional architectural ablations remain pending; a bounded
class-weight pilot comparison already exists in Phase 11.
