# Lightweight Shot Boundary Detection — Model Architecture

## 1. Overview

The proposed architecture combines a shared lightweight spatial CNN,
explicit temporal embedding differences and a noncausal residual
Temporal Convolutional Network (TCN).

The detector is designed for offline video analysis and identifies
two types of shot boundaries:

- Hard cuts.
- Gradual transitions.

All trainable components are intended to be trained from scratch.

This document describes the initial architecture candidate.
The final experimental architecture has not yet been selected.

## 2. Architecture Diagram

```mermaid
flowchart TD
    A["RGB Video Window<br/>B × 256 × 3 × 36 × 64"]
    B["RGB Normalization<br/>Float32 — [0,1]"]
    C["Shared Lightweight Spatial CNN<br/>Stem + 5 Inverted Residual Blocks"]
    D["Global Average Pooling<br/>Linear Projection + LayerNorm"]
    E["Frame Embeddings<br/>B × 256 × 128"]
    F["Absolute Temporal Differences<br/>B × 256 × 128"]
    G["Feature Concatenation<br/>B × 256 × 256"]
    H["Feature Projection<br/>B × 256 × 64"]
    I["Residual TCN Block 1<br/>Dilation 1"]
    J["Residual TCN Block 2<br/>Dilation 2"]
    K["Residual TCN Block 3<br/>Dilation 4"]
    L["Residual TCN Block 4<br/>Dilation 8"]
    M["Residual TCN Block 5<br/>Dilation 16"]
    N["Classification Head<br/>B × 256 × 2"]
    O["Hard Cut Probability"]
    P["Gradual Transition Probability"]
    Q["Core Extraction and Stitching"]
    R["Temporal Event Postprocessing"]
    S["Detected Shot Boundaries"]

    A --> B --> C --> D --> E
    E --> F
    E --> G
    F --> G
    G --> H --> I --> J --> K --> L --> M --> N
    N --> O
    N --> P
    O --> Q
    P --> Q
    Q --> R --> S
```

## 3. Input Specification

| Property | Value |
|---|---|
| Spatial width | 64 |
| Spatial height | 36 |
| Color channels | RGB |
| Temporal window | 256 frames |
| Left context | 63 frames |
| Core size | 131 frames |
| Right context | 62 frames |
| Tensor layout | BTCHW |
| Storage dtype | uint8 |
| Normalized dtype | float32 |
| Normalization range | [0,1] |

The preprocessing pipeline preserves decoded presentation order
and applies display-aware letterboxing.

Virtual temporal positions are identified through explicit
input masks.

## 4. Spatial Encoder

The spatial encoder is shared across all temporal positions
and processes each frame independently.

| Stage | Channels | Height | Width |
|---|---:|---:|---:|
| Input | 3 | 36 | 64 |
| Convolutional stem | 16 | 18 | 32 |
| Inverted residual block 1 | 16 | 18 | 32 |
| Inverted residual block 2 | 32 | 9 | 16 |
| Inverted residual block 3 | 32 | 9 | 16 |
| Inverted residual block 4 | 64 | 5 | 8 |
| Inverted residual block 5 | 64 | 5 | 8 |
| Global average pooling | 64 | 1 | 1 |
| Embedding projection | 128 | - | - |

### Design choices

- Inverted residual blocks with expansion factor two.
- Depthwise spatial convolutions.
- Pointwise expansion and projection convolutions.
- GroupNorm for spatial feature normalization.
- ReLU6 activation.
- Residual connections when dimensions are compatible.
- Global average pooling.
- A 128-dimensional embedding projection with LayerNorm.
- Explicit masking of virtual frame embeddings.

Frame-wise normalization must not introduce dependencies
between temporal positions.

Trainable parameters: 42,672.

## 5. Temporal Feature Fusion

Let e_t denote the learned embedding of frame t.

Explicit temporal differences are computed as:

    d_t = abs(e_t - e_(t-1))

Differences are valid only between adjacent real frames
belonging to the same video.

The first video frame and invalid predecessor relationships
produce zero difference features.

Frame embeddings and temporal differences are concatenated:

    z_t = concat(e_t, d_t)

The resulting 256-dimensional feature vector is projected
to 64 dimensions using a linear layer, LayerNorm and ReLU6.

Virtual temporal positions are masked.

Trainable parameters: 16,512.

## 6. Temporal Convolutional Network

The temporal model contains five noncausal residual blocks.

| Block | Dilation | Kernel size | Feature receptive field |
|---|---:|---:|---:|
| 1 | 1 | 3 | 5 |
| 2 | 2 | 3 | 13 |
| 3 | 4 | 3 | 29 |
| 4 | 8 | 3 | 61 |
| 5 | 16 | 3 | 125 |

Each block contains:

- Two dilated temporal convolutions.
- 64 input and output channels.
- Dilation-matched symmetric padding.
- Per-position LayerNorm.
- ReLU6 activation.
- A residual connection.
- Explicit intermediate and output masking.

The temporal feature receptive field is 125 positions.

The predecessor relationship introduced by explicit temporal
differences increases the raw-frame receptive field to
126 positions.

Required context:

- Left context: 63 frames.
- Right context: 62 frames.

The noncausal design requires future frames and is not
a zero-latency online detector.

Trainable parameters: 124,160.

## 7. Classification Head

The classification head projects each 64-dimensional temporal
feature into two independent logits.

| Channel | Meaning |
|---|---|
| 0 | Hard cut |
| 1 | Gradual transition |

Independent sigmoid probabilities are used rather than a
mutually exclusive softmax.

Output tensor:

    [B, 256, 2]

Trainable parameters: 130.

## 8. Training Objective

Training uses masked binary cross-entropy with logits.

The initial positive class weights are derived exclusively
from training supervision statistics.

The loss excludes:

- Virtual temporal positions.
- Context-only positions.
- The first video frame.
- Ambiguous annotation regions.
- Unknown supplemental supervision.

Inactive channels are excluded from the channel average.

All-masked batches must not trigger an optimizer update.

Supplemental positive-only supervision is disabled in the
primary training configuration and remains an optional
controlled experiment.

## 9. Inference and Event Reconstruction

Inference processes temporal windows and retains only
their real core positions.

Core predictions are stitched together to reconstruct the
complete per-video probability sequence.

Event postprocessing operates on this reconstructed sequence,
not independently on each temporal window.

Hard cuts are reconstructed as intervals [t-1,t].

Consecutive hard-cut candidates are reduced using deterministic
probability peak selection.

Gradual events are reconstructed from consecutive positive
arrival positions.

The initial conflict-resolution policy assigns priority
to selected hard-cut positions.

Thresholds, minimum gradual duration and optional gap merging
are defined by the postprocessing candidate configuration.

Final calibration must use development data only.

The official test set must not be used for configuration
or threshold selection.

## 10. Analytical Model Complexity

| Component | Trainable parameters | MAC per position |
|---|---:|---:|
| Spatial encoder | 42,672 | 3,352,576 |
| Temporal feature fusion | 16,512 | 16,384 |
| Temporal convolutional network | 124,160 | 122,880 |
| Classification head | 130 | 128 |
| Total | 183,474 | 3,491,968 |

### Additional estimates

- Kernel weights: 180,080.
- Normalization parameters: 3,392.
- Bias parameters: 2.
- Total trainable parameters: 183,474.
- FP32 parameter memory: approximately 0.700 MiB.
- FP16 parameter memory: approximately 0.350 MiB.
- MAC per 256-position window: 893,943,808.
- Convolution and linear FLOPs per window: 1,787,887,616.
- Full-window input-to-core ratio: 256/131.

The FLOP estimate uses the two-FLOPs-per-MAC convention.

The reported complexity does not include all normalization,
activation, pooling, masking and postprocessing operations.

Parameter memory does not represent peak training memory.

## 11. Design Validation

The initial architecture candidate has undergone:

- Analytical spatial shape validation.
- Analytical parameter and MAC calculation.
- Synthetic temporal difference validation.
- Analytical temporal receptive-field validation.
- Numerical reference loss validation.
- Synthetic full-sequence versus chunked inference validation.
- Synthetic event postprocessing validation.

The temporal boundary reference validation demonstrated
full/chunked numerical equivalence under the proposed
intermediate masking policy.

A negative control demonstrated that omitting intermediate
masking can introduce boundary contamination.

These reference checks do not replace validation of the
actual PyTorch model.

## 12. Pending Implementation and Experimental Validation

The following activities remain pending:

- PyTorch model implementation.
- Actual trainable parameter verification.
- Full-model temporal boundary equivalence.
- Gradient and masked-loss verification.
- GPU execution validation.
- Training memory and throughput measurements.
- Training and validation experiments.
- Architecture ablation studies.
- Final threshold calibration.
- Comparison against external baselines.

No model accuracy or runtime superiority is claimed
at this stage.

## 13. Configuration and Reproducibility

The consolidated architecture descriptor is:

    configs/model/lightweight_sbd_v1.json

It references the following component configurations:

- spatial_encoder_v1.json
- temporal_fusion_v1.json
- temporal_tcn_v1.json
- classification_loss_v1.json
- boundary_validation_v1.json
- transition_postprocessing_v1.json
- model_complexity_v1.json

Component configuration checksums are recorded in the
consolidated descriptor.

The preprocessing configuration is also referenced to
preserve compatibility between the model and dataset pipeline.

The descriptor is an architecture and provenance reference.
Automatic runtime configuration remains pending implementation.
