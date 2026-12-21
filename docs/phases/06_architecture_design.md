# Phase 06 — Architecture Design

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Execution date:** 2026-12-21  
**Repository:** `lightweight-shot-boundary-detection` (branch `main`)  
**Starting checkpoint:** `a76a2465562b10ad09b2f4ee6e1ced53ef0bf651` — Complete Phase 05 data preprocessing and dataset pipeline  
**Status:** Initial architecture specified, analytical estimates consolidated, numerical reference checks and 148-test regression passed; completion with reservations recommended. Report import, coordination-document reconciliation and Git closure remain pending.

## 1. Objective, scope and scientific safeguards

Phase 06 translates the preliminary architecture proposed in Phase 02 into an explicit, versioned specification compatible with the implemented Phase 05 preprocessing pipeline. The goal is to design an original compact detector for hard cuts and gradual transitions in video, with sufficient temporal context and a tractable implementation on the available HPC resources. The project will compare the custom trained model with PySceneDetect and pretrained TransNetV2 using the common, locally validated ClipShots evaluation collection, subject to a later evaluation-protocol freeze.

The design consists of a shared frame-wise two-dimensional convolutional encoder, an explicit absolute change feature derived from learned embeddings, a noncausal residual temporal convolutional network and two independent frame-level classification logits. The proposed design is motivated by the Phase 02 literature review and the Phase 04/05 data findings. It is not a reproduction of one particular baseline architecture and is not claimed to be a novel published method or a proven improvement. No accuracy, speed, memory-efficiency or superiority claim is made from the analytical estimates alone.

The author continued the design work while the instructor's response to the revised proposal remained outstanding. This phase is conceptual architecture design with lightweight synthetic reference checks; it does not implement a trainable PyTorch model or run any substantive training workload. The instructor approval prerequisite remains distinct from the author's scoped decisions to proceed with earlier data acquisition, preprocessing and design activities. Before any subsequent substantive implementation or training, reconcile that prerequisite with the recorded project decisions and obtain the appropriate explicit authorization; do not record instructor approval unless actually received.

No new final-test prediction, evaluation score or model-based test-set selection was performed. Phase 04 had already included descriptive statistics of the official test annotations, so the test collection must not be characterized as wholly unseen at the annotation level. The design uses the Phase 05 training-only class balance and candidate geometry results, not final-test performance. All 500 official test videos remain reserved for the planned final comparison. The proposed model, thresholds, training choices and evaluation procedure have not yet been experimentally frozen.

### 1.1 Roadmap activities and scope

| Step | Activity | Result |
| --- | --- | --- |
| 06.1 | Architecture requirements and preliminary design reconciliation | Initial candidate defined |
| 06.2 | Spatial encoder | Shapes, operation choices and weight estimates specified |
| 06.3 | Temporal feature fusion | Explicit difference and projection contract checked |
| 06.4 | Temporal convolutional network | Dilations, residual blocks and receptive field specified |
| 06.5 | Classification head and training loss | Independent logits and masked weighted loss reference checked |
| 06.6 | Temporal boundary policy | Synthetic full/chunked equivalence and negative control passed |
| 06.7 | Temporal event postprocessing | Nine synthetic reference checks passed |
| 06.8 | Analytical model complexity | Parameter, MAC and individual tensor estimates reproduced |
| 06.9 | Consolidated architecture and configuration | Versioned descriptor, diagram and source digests created |
| 06.10 | Report and phase closure | Preliminary closure validation passed; import and Git closure pending |

## 2. Source snapshot and architecture requirements (06.1)

### 2.1 Validated data contract

The physical acquisition and analysis phases established a canonical source inventory of 5,917 annotation identities, including one unavailable zero-byte training video. All 5,916 nonempty physical videos passed the Phase 03 acquisition checks. Phase 04 excluded selected duplicate/conflicting records from development without deleting source data and created the deterministic split. Phase 05 implemented the data interface, masks, windows, sampling and batch collation.

| Role | Active videos | Decoded frames | Eligible primary/role-specific windows |
| --- | ---: | ---: | ---: |
| Training | 3,273 | 21,108,285 | 162,717 |
| Validation | 364 | 2,341,034 | 18,049 |
| Supplemental | 1,752 | 5,871,911 | 7,358 |
| Official test | 500 | 3,241,806 | Not indexed for development supervision |

The supplemental inventory includes 756 videos without effective positives; its 7,358 eligible windows are from 996 selected videos and remain separate. The primary training candidate excludes supplemental supervision; exhaustive training membership remains the initial candidate with the deterministic rotating stratified subsets retained for a controlled alternative. Validation membership remains complete. The test data pipeline and event evaluator are separate future deliverables.

| Pinned source | SHA-256 |
| --- | --- |
| `manifests/dataset_manifest.jsonl` | `f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00` |
| `manifests/development_split_v1.jsonl` | `1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff` |
| `manifests/development_window_index_v1.jsonl` | `e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316` |
| `audit/target_coverage_v1_summary.json` | `b5c79628797f3fdbbc9beb00a3c78977be24506500b3388678cfe544a0b2c87f` |
| `configs/dataset/clipshots_pipeline_v1.json` | `9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92` |

Manifest and audit paths in the first four rows are relative to the external dataset root `$HOME/datasets/clipshots`. They are prior pinned provenance, not a new full physical dataset audit in this phase. The consolidated model descriptor directly references the existing preprocessing configuration. Phase 05 established Python 3.10.22, NumPy 2.2.6, OpenCV 4.12.0 and FFmpeg 9.0.2 in `sbd-ml`. The current checks reused that environment for numerical references and the existing unit suite and used the available Python interpreter for standard-library calculations. A working PyTorch GPU environment was not verified here. Phase 00 previously verified a V100-SXM2-32GB allocation; hardware-specific performance and memory tests remain pending.

### 2.2 Design requirements and rationale

- Retain the display-aware 64 × 36 RGB input candidate with native decoded-frame ordering, no training-time temporal resampling in the initial contract, and explicit valid input/core/supervision masks. Alternative spatial resolutions remain development-only ablations.
- Share a compact 2D network across all frames. Process spatial information independently before temporal modeling to avoid large dense spatiotemporal convolutional feature maps. This does not guarantee better performance than a 3D CNN; spatial pooling and low resolution may discard useful transition cues.
- Make inter-frame change explicit in learned feature space, rather than inserting PySceneDetect or TransNetV2 predictions as features. Keep an embedding-only fusion ablation available to assess the contribution of the difference path.
- Use a noncausal temporal convolutional network with symmetric context because the initial task is offline shot boundary detection. Do not frame the model as zero-latency online detection.
- Match the actual supervision contract: two independent hard/gradual targets, unknown/ambiguous labels masked, first-frame exclusion, and frame-level predictions reconstructed into event intervals.
- Specify boundary masking within the model and prove chunk alignment before training or evaluating the detector. A window-level output mask alone is not sufficient in a multilayer temporal network.
- Report kernel weights, full trainable parameter counts, MAC convention, temporal halo overhead and parameter versus activation memory separately. No arbitrary accuracy result or strict 200,000-parameter cap is imposed.

The Phase 02 illustrative architecture counted 180,144 convolution and linear kernel weights using a three-logit head and omitting normalization and bias parameters. The updated design uses two logits, removing 64 head weights and giving 180,080 kernel weights. Normalization affine parameters and the two head biases are now included in the total of 183,474 trainable parameters. These are compatible estimates under different specified assumptions, not conflicting measured counts.

### 2.3 Tensor and temporal contract

| Tensor or setting | Shape / meaning |
| --- | --- |
| Video batch | `[B, 256, 3, 36, 64]`, BTCHW; uint8 at data boundary |
| Model input | Same logical layout, normalized float32 RGB in [0,1] |
| Frame embedding | `[B, 256, 128]` (BTC) |
| Difference embedding | `[B, 256, 128]` |
| Concatenation | `[B, 256, 256]` |
| Projected temporal feature | `[B, 256, 64]` |
| TCN output | `[B, 256, 64]` |
| Classification logits / targets | `[B, 256, 2]`, hard-cut and gradual channels |
| Input mask / core mask | `[B, 256]`, boolean |
| Supervision mask | `[B, 256, 2]`, boolean |
| Global frame indices | `[B, 256]`, int64; virtual positions use -1 |
| Temporal window | 63 left + 131 core + 62 right = 256 positions |

Batch size is not fixed; Phase 07/08 must determine data-to-device conversion, numerical precision, actual model interfaces and memory constraints. The reference logical TCN layout is BTC; an implementation may transpose to BCT for convolution and back to BTC for per-position normalization and output without changing semantics.

## 3. Shared lightweight spatial encoder (06.2)

Configuration: `configs/model/spatial_encoder_v1.json`.

The encoder receives normalized RGB frames and applies the same weights independently to every temporal position. One implementation can flatten batch and time into a frame batch, apply the encoder and reshape the resulting embeddings. Spatial normalization must be independent of other frames, batch composition and video window extent. The input mask is applied to produce zero embedding at virtual temporal positions; valid spatial letterbox pixels and virtual temporal positions are different concepts.

### 3.1 Layer design

The stem is a bias-free 3 × 3 convolution from 3 to 16 channels, stride 2, padding 1, followed by GroupNorm (eight groups, affine parameters, epsilon 1e-5) and ReLU6. Each inverted residual block has an explicit 1 × 1 expansion with expansion factor 2, a 3 × 3 depthwise convolution with the specified spatial stride and padding 1, and a 1 × 1 projection. Convolutions are bias-free. Expansion and depthwise stages use GroupNorm and ReLU6; the projection uses GroupNorm without a post-projection activation. A residual addition is present only if input/output channels and spatial resolution agree. No extra learned residual projection is counted.

After the final spatial block, global adaptive average pooling gives a 64-dimensional vector. A bias-free 64 → 128 linear layer and affine LayerNorm (epsilon 1e-5) form the frame embedding, with no additional embedding activation specified. Global average pooling controls parameter count but may lose spatially localized information; this is a design trade-off to test.

| Stage | Channels in → out | Stride | Shape C × H × W | Kernel weights | Convolution/linear MAC per frame | Residual |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Input | — | — | 3 × 36 × 64 | — | — | — |
| Stem | 3 → 16 | 2 | 16 × 18 × 32 | 432 | 248,832 | No |
| Block 1 | 16 → 16 | 1 | 16 × 18 × 32 | 1,312 | 755,712 | Yes |
| Block 2 | 16 → 32 | 2 | 32 × 9 × 16 | 1,824 | 483,840 | No |
| Block 3 | 32 → 32 | 1 | 32 × 9 × 16 | 4,672 | 672,768 | Yes |
| Block 4 | 32 → 64 | 2 | 64 × 5 × 8 | 6,720 | 481,792 | No |
| Block 5 | 64 → 64 | 1 | 64 × 5 × 8 | 17,536 | 701,440 | Yes |
| Global average pooling | 64 → 64 | — | 64 × 1 × 1 | 0 | Excluded from MAC count | — |
| Linear projection | 64 → 128 | — | 128 | 8,192 | 8,192 | — |
| **Total** | | | | **40,688** | **3,352,576** | |

For an inverted residual block with input channels C_in, output channels C_out and expanded width E = 2 C_in, the kernel weight expression is:

    weights = C_in E + 9 E + E C_out.

For the MAC calculation, the expansion convolution operates on the pre-stride spatial grid, while depthwise and projection operate on the post-stride grid. The output-size calculations use the specified padding and stride, including rounding up the odd height from 9 to 5 at block 4. Multiplying each layer's kernel weights by the corresponding spatial output area gives the tabulated convolutional MAC count. Pooling, normalization, activation, mask operations and residual additions are excluded.

### 3.2 Affine normalization and parameters

GroupNorm contributes a trained scale and shift per channel for each normalization layer. Across the stem and five blocks the analytical total is 1,728 affine parameters. Embedding LayerNorm contributes 2 × 128 = 256 parameters.

| Contribution | Trainable parameters |
| --- | ---: |
| Spatial convolution and embedding kernels | 40,688 |
| GroupNorm affine parameters | 1,728 |
| Embedding LayerNorm affine parameters | 256 |
| Convolution/linear biases | 0 |
| **Total** | **42,672** |

A full 256-position window has an estimated 858,259,456 spatial encoder MAC under dense processing. The reported analytical shape and parameter check passed on the cluster. The spatial encoder is specified at this point, not instantiated or profiled in PyTorch. The actual forward and backward implementation must match this table before interpreting the parameter count as a measurement.

## 4. Explicit temporal feature fusion (06.3)

Configuration: `configs/model/temporal_fusion_v1.json`.

Let e_t be the 128-dimensional learned embedding at time t. Define the difference feature element-wise:

    d_t = |e_t - e_(t-1)|, if a valid adjacent real-frame predecessor exists;
          0, otherwise.

The previous position must correspond to the same video and the immediately preceding global frame. The first true video frame, virtual current or preceding positions, and an unavailable predecessor at the left edge of an independently processed window cannot produce a meaningful difference. The effect of the latter is confined to the halo when the core has the specified context. Differences must not reset at every emitted core boundary; they are computed using available context positions, then restricted by core extraction.

Concatenate the visual representation with the explicit change representation and project it:

    z_t = concat(e_t, d_t)            # 256 features
    f_t = ReLU6(LayerNorm(W z_t))    # 64 features

The linear projection is bias-free. Mask the output at virtual positions even if the affine normalization and activation would make those positions nonzero. The absolute difference does not preserve the sign of a visual change; the original embedding remains available to the temporal network.

| Contribution | Count |
| --- | ---: |
| Projection weights | 256 × 64 = 16,384 |
| LayerNorm affine parameters | 128 |
| Total trainable parameters | 16,512 |
| MAC per temporal position | 16,384 |
| MAC per 256 positions | 4,194,304 |

The cumulative encoder/fusion parameter estimate is 59,184. In a future controlled no-explicit-difference ablation, project the 128-dimensional embedding directly to 64 features. The smaller input projection changes the parameter count and compute budget, so a resulting accuracy difference must not be attributed to the change feature without reporting this difference.

### 4.1 Synthetic validation receipt

The initial border check used global indices `[-1, 0, 1, 2, -1]` and a reduced embedding dimension. It produced differences `[[0,0], [0,0], [3,4], [0,2], [0,0]]`. The real first frame and virtual positions therefore produced zero difference vectors, while adjacent real positions retained their expected changes. A separate interior-window reference checked concatenation and projection shapes of `(2, 256, 256)` and `(2, 256, 64)` and preserved interior differences. These are synthetic mathematical checks of the intended operation, not a trained embedding experiment.

## 5. Residual noncausal temporal convolutional network (06.4)

Configuration: `configs/model/temporal_tcn_v1.json`.

The temporal network operates on 64 channels with five residual blocks. Each block contains two bias-free 1D convolutions of kernel size 3, stride 1, the block's dilation and symmetric padding equal to that dilation. Per-position affine LayerNorm (epsilon 1e-5) and ReLU6 are used. The residual branch retains the same dimensions, and there is no learned skip projection or initial dropout.

### 5.1 Block contract and normalization

For a block input x and a broadcast real-position mask m, the design is:

    h = m * ReLU6(LN_1(Conv_d_1(x)))
    g = m * LN_2(Conv_d_2(h))
    y = m * ReLU6(x + g)

The block input is already masked. LayerNorm operates on channel features at a single time position, not across the whole video/window dimension. Intermediate masking after the first convolutional stage prevents invalid virtual activations from entering the second convolution. Masking the second stage and residual output retains the virtual-position invariant across blocks. In the actual implementation, masked positions should be made reliably zero and nonfinite-value handling should be tested. The reference design assumes finite model activations.

| Block | Dilation | Padding | Feature receptive field after block | Trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 5 | 24,832 |
| 2 | 2 | 2 | 13 | 24,832 |
| 3 | 4 | 4 | 29 | 24,832 |
| 4 | 8 | 8 | 61 | 24,832 |
| 5 | 16 | 16 | 125 | 24,832 |
| **Total** | | | **125** | **124,160** |

Each block has 2 × 3 × 64 × 64 = 24,576 convolution weights and two affine LayerNorm layers of 2 × 64 parameters each, giving 24,832 trainable parameters. Across all blocks, the convolution weights are 122,880 and affine normalization parameters are 1,280. The TCN contributes 122,880 convolutional MAC per input position, or 31,457,280 MAC per 256-position window. The cumulative encoder, fusion and TCN parameters are 183,344.

### 5.2 Receptive-field derivation

For two kernel-3 convolutions at each dilation, receptive-field width after all five blocks is:

    R_features = 1 + 2 * (3 - 1) * (1 + 2 + 4 + 8 + 16)
               = 125 positions.

Each block extends the maximum radius by 2 times its dilation. The final feature neighborhood is from t-62 through t+62 (inclusive). The difference feature at its leftmost position additionally depends on the raw frame immediately preceding it. Thus the raw-frame neighborhood is:

    [t - 63, t + 62], inclusive
    R_raw = 63 + 1 + 62 = 126 frames.

This explains the apparent left/right asymmetry despite symmetric temporal convolution. The extra predecessor is not a new dilated layer. A 256-position input window therefore supports 131 disjoint emitted core positions with the entire interior dependency neighborhood available. Padding handles true video boundaries; it does not permit missing interior context. No core positions need to be discarded at the true start or end solely because a virtual position is in their neighborhood.

The reported analytical validation confirmed the receptive-field progression 5, 13, 29, 61, 125 and raw-frame offsets -63 through +62. This matches the initial Phase 05 window specification exactly. The structural receptive field specifies possible dependencies; it does not establish that the trained model will exploit all 126 frames or capture every long gradual transition. Longer transitions and alternate dilation patterns remain empirical questions.

## 6. Classification head and masked training objective (06.5)

Configuration: `configs/model/classification_loss_v1.json`.

### 6.1 Independent event channels

A point-wise linear layer maps the 64-dimensional TCN feature to two logits, with a bias for each channel. Since supervision can be partially known and the data pipeline provides independent channel masks, the proposed head is not a three-class mutually exclusive softmax.

| Index | Target | Event-to-frame convention |
| --- | --- | --- |
| 0 | Hard cut | A valid closed interval [b,e] of length e-b=1 marks arrival frame e |
| 1 | Gradual transition | A valid interval of length e-b>1 marks arrivals b+1 through e inclusive |

Predicted probabilities are the independent sigmoids of the logits. During training, the loss operates directly on logits for numerical stability. The head has 64 × 2 = 128 kernel weights and two biases, hence 130 trainable parameters and 128 MAC per temporal position. No negative class logit is required. The total parameter count becomes 183,474.

### 6.2 Supervision and initial class weighting

The Phase 05 target/mask audit gives the following effective training and validation counts. These are not merely raw event numbers: gradual events span multiple arrival positions and ambiguous positions can be masked.

| Role | Channel | Supervised positives | Supervised negatives | Masked positions |
| --- | --- | ---: | ---: | ---: |
| Training | Hard cut | 104,250 | 20,998,749 | 5,286 |
| Training | Gradual | 366,415 | 20,736,584 | 5,286 |
| Validation | Hard cut | 12,186 | 2,328,482 | 366 |
| Validation | Gradual | 35,728 | 2,304,940 | 366 |
| Supplemental | Hard cut | 4,519 | 0 | 5,867,392 |
| Supplemental | Gradual | 108,675 | 0 | 5,763,236 |

Training and validation reference-based negatives are unmarked positions outside ambiguity masks; they are weak reference negatives, not independently verified absence of every visual transition. Unknown supplemental positions are not negatives. Only training-role counts are used to choose the initial positive class weights. The initial moderated balancing candidate is positive weight sqrt(N_c/P_c) and negative weight 1. This responds to the extreme imbalance without directly using the full negative-to-positive ratio. It is not a tuned optimum.

| Training channel | N_c / P_c | sqrt(N_c / P_c) candidate |
| --- | ---: | ---: |
| Hard cut | 201.4268489209 | 14.1924926958 |
| Gradual | 56.5931634895 | 7.5228427798 |

Unweighted masked BCE and full N/P weighting are potential controls. Their comparison must consider sampling strategy, calibration and per-channel supervision. Simultaneously using oversampling and aggressive class weighting can overcompensate imbalance, so this combination is not selected by default.

### 6.3 Loss reduction and invalid labels

Let z_i,c be a logit, y_i,c a binary target and M_i,c the final supervision mask. This mask includes the actual core policy; the context and virtual positions do not contribute to the supervised objective. For each channel c, select S_c = {i : M_i,c is true} before the loss is evaluated. For positive class weight w_c, a numerically stable expression for a supervised element is:

    ell_c(z, y) = (1-y) softplus(z) + w_c y softplus(-z).

The per-channel loss is the sum of supervised element losses divided by |S_c|, not the total number of window positions or the sum of weights. The overall loss is the mean over channels whose supervised set is nonempty. The formulas assume binary targets. The implementation must exclude unknown positions before evaluating the loss so an invalid logit at a masked position cannot cause a 0 × NaN result. The first frame, ambiguity masks, context-only positions and all virtual positions are excluded as established in Phase 05. Mask overrides positive labels when ambiguity is present.

If both supervised sets are empty, there is no meaningful primary loss and no optimizer update should occur; skipping the optimizer step is important because optimizer state, momentum and weight decay can otherwise change parameters. The initial design does not fix gradient accumulation or multi-worker reduction semantics: these must preserve effective weighting when implemented. In particular, averaging per-batch means without regard to effective counts is not automatically equivalent to a global channel loss.

Supplemental supervision is disabled in the primary candidate. A possible future experiment uses a separate unweighted positive-only masked BCE component combined as L_primary + lambda L_supp, with lambda unset and selected using development data only. Positive-only data by itself do not constrain false positives and are not a complete standalone training objective. An absent annotated event in the supplemental set remains unknown.

### 6.4 Numerical reference validation

The cluster reference output recorded:

| Check | Result |
| --- | --- |
| Weighted masked loss equals analytical calculation | PASS |
| Unknown and masked logits do not affect the loss | PASS |
| Inactive channels excluded from channel average | PASS |
| All-masked batch requires no loss update | PASS |
| Numerically stable extreme-logit loss | PASS |
| Positive-only supplemental loss reference | PASS |

The reported synthetic weighted loss was 5.239877000750733, and the supplemental loss reference was 0.6931471805599453. These arbitrary synthetic values are reference test receipts, not training or validation losses. Actual PyTorch autograd, masked gradient exclusion, optimizer-step control, mixed precision, loss aggregation and supplemental integration have not been tested yet.

## 7. Temporal boundary equivalence and masking (06.6)

Configuration: `configs/model/boundary_validation_v1.json`. Persistent reference: `scripts/inference/validate_temporal_boundary_reference.py`.

### 7.1 Why a boundary policy is needed

A finite isolated full-video convolution treats positions beyond the true video as zero. In a fixed-size chunk, virtual positions are represented as actual tensor elements; convolution of neighboring real features and affine normalization can create nonzero values there. In a later convolution these virtual activations may feed back into the real positions. Padding the input once or masking only the final classification outputs does not necessarily reproduce finite-sequence behavior. The proposed per-position mask is therefore applied to embeddings, fusion and intermediate temporal stages, as well as residual outputs. It is distinct from the loss mask.

The reference comparison uses one temporal sequence and the same synthetic parameter arrays for full-sequence processing and processing fixed-size windows. It uses the Phase 05 actual window construction with the 63/131/62 partition, computes valid predecessor differences, retains real core positions and stitches those positions back into global order. Thus every real global position must be covered exactly once. Numeric equivalence is tested on logits before probability thresholding or event merging.

### 7.2 Synthetic reference method

The reference uses deterministic synthetic features and weights with seed 42, reduced dimensions (embedding width 4, temporal width 8), NumPy float64, the proposed five-block dilation schedule and the intended intermediate/output masking policy. The reference tolerance is 1e-10. It does not execute the full 128-dimensional visual embeddings, real CNN, or PyTorch implementation. The negative control relaxes intermediate masking to expose the contamination mechanism. It is not an empirically measured recall or precision difference.

### 7.3 Observed final rerun

| Real sequence length | Windows | Max absolute reference logit error | Reported unmasked-control error | Result |
| ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 4.441e-16 | 9.496e-01 | PASS |
| 70 | 1 | 0.000e+00 | 1.010e+00 | PASS |
| 131 | 1 | 0.000e+00 | 1.266e+00 | PASS |
| 132 | 2 | 0.000e+00 | 7.728e-01 | PASS |
| 256 | 2 | 0.000e+00 | 1.103e+00 | PASS |
| 263 | 3 | 0.000e+00 | 1.008e+00 | PASS |
| 400 | 4 | 0.000e+00 | 1.259e+00 | PASS |
| 1024 | 8 | 0.000e+00 | 9.513e-01 | PASS |

All eight lengths passed. The largest observed masked-reference difference was 4.441e-16, within the specified float64 tolerance; seven lengths showed zero difference in the printed precision. The negative control showed appreciable mismatch for every length, with maximum reported error 1.266, confirming the importance of intermediate virtual-position masking for this synthetic setup. This provides evidence for the design and window alignment, not an unconditional mathematical guarantee for a different implementation or arbitrary floating-point kernels.

### 7.4 Required actual model checks

The later PyTorch model should be tested in evaluation mode on full-video and stitched-window logits, with identical inputs and parameters, using a justified float32 tolerance (initial proposed absolute tolerance 1e-5, relative tolerance 1e-4). Verify short, one-frame, exact-core, partial-core and multi-window inputs, per-position indices and both heads; include real-video examples and a negative control when practical. The spatial network must preserve frame independence, and output extraction must exclude virtual positions. The first real video position may have a logit but remains excluded from boundary supervision and event decoding. If GPU convolution kernels, mixed precision or different tensor batching yield larger errors, diagnose numerical versus structural effects rather than silently relaxing the tolerance. The Phase 05 window parameters and indices must be versioned and revalidated if the architecture or context changes.

## 8. Transition reconstruction and postprocessing (06.7)

Configuration: `configs/model/transition_postprocessing_v1.json`. Persistent reference: `scripts/inference/validate_transition_postprocessing_reference.py`.

Postprocessing is a separate stage after model output stitching. Inputs are per-video, finite hard/gradual probability pairs in [0,1] with shape [N,2], in the original decoded-frame index order. Do not independently decode each window; otherwise consecutive runs and gradual intervals crossing chunk boundaries may be fragmented. Frame zero cannot represent an arrival transition and is excluded before candidate extraction.

### 8.1 Initial event decoding policy

| Property | Initial candidate |
| --- | --- |
| Hard probability threshold | 0.5, inclusive >= |
| Gradual probability threshold | 0.5, inclusive >= |
| Hard run reduction | One maximum-probability peak; earliest index on ties |
| Hard event coordinates | [t-1,t] |
| Gradual run minimum | Two consecutive marked arrival positions after processing |
| Gradual optional gap merge | Default 0; candidate gaps 0, 1, 2 |
| Conflict resolution | Selected hard arrival positions take priority |
| Gradual confidence | Mean of probabilities across reconstructed arrival positions |

For each maximal consecutive run of hard candidates, choose the highest-probability position, breaking a tie deterministically in favor of the earliest. Each selected hard arrival t maps to the closed event [t-1,t]. Under this heuristic two genuinely consecutive hard cuts could collapse into one run; this is a known limitation and not a proven optimal decoder.

Gradual arrival candidates form consecutive runs. Optional gap merging can connect close runs under the configured gap policy. Remove selected hard arrival positions from those reconstructed runs, split them if necessary and reapply the minimum gradual length. An inclusive run of arrival positions from s through e maps to the closed event [s-1,e]. The minimum length of two arrival positions ensures the gradual interval has e-b>1. A hard and a gradual event may touch at an endpoint, but the decoding policy prevents overlap of event interiors. Reconstructed intervals must satisfy 0 <= b < e < N. Scores are heuristic confidence summaries, not verified calibrated probabilities of entire events.

The 0.5 thresholds are starting values, not optimized settings. Independent threshold candidates from 0.1 to 0.9 and optional gap merging are retained for controlled development-only calibration. Final selection should consider the common event-matching protocol and its objective, which remain proposed rather than frozen in this phase. Hard priority, minimum-duration and peak reduction may constrain gradual recall or cause fragmentation and should be reexamined on development data if necessary. Validation-calibrated settings must be versioned and frozen before the official test comparison.

### 8.2 Observed synthetic reference checks

| Check | Result |
| --- | --- |
| Hard-cut arrival-frame mapping | PASS |
| Hard-run peak selection and earliest tie | PASS |
| Gradual arrival-frame mapping | PASS |
| Insufficient gradual duration rejected | PASS |
| Temporal boundary positions handled | PASS |
| Deterministic hard/gradual conflict resolution | PASS |
| Configurable gap merging | PASS |
| Short and transition-free videos | PASS |
| Nonfinite probabilities rejected | PASS |

The final rerun reported nine reference checks passed, valid decoded event geometry and prevention of interior event overlap. This reference does not implement the common event evaluator, prove event recovery on real detector outputs, or resolve the known limitations of the official ClipShots matching script. The evaluation implementation must separately specify one-to-one matching, tolerance/overlap semantics, invalid annotations and type compatibility, and verify metrics and test-set coverage. See Phase 04 for the local annotation and evaluation audit.

## 9. Analytical complexity and memory (06.8)

Configuration: `configs/model/model_complexity_v1.json`. Persistent calculation: `scripts/training/analyze_model_complexity.py`.

The script consolidates the independently derived component constants, checks the expected arithmetic totals, records input/reference configuration hashes, computes parameter/MAC shares and individual tensor sizes, and compares any existing output byte for byte. It uses standard-library Python only; it is not a framework-level profiler and does not automatically infer operation graphs from JSON configurations. Changes to component definitions require re-derivation and validation rather than simply changing the pinned hashes.

### 9.1 Full trainable parameter count

| Component | Kernel weights | Normalization | Biases | Total | Share of total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial encoder | 40,688 | 1,984 | 0 | 42,672 | 23.258% |
| Temporal fusion | 16,384 | 128 | 0 | 16,512 | 9.000% |
| TCN | 122,880 | 1,280 | 0 | 124,160 | 67.672% |
| Classification head | 128 | 0 | 2 | 130 | 0.071% |
| **Total** | **180,080** | **3,392** | **2** | **183,474** | **100%** |

The TCN accounts for the largest fraction of the proposed trainable parameters, while the spatial encoder is expected to dominate arithmetic because its kernels are reused over spatial output grids. The total is approximately 0.183 million parameters, subject to actual implementation matching the specified architecture.

### 9.2 Multiply-accumulate operations

| Component | MAC per processed position | MAC per 256-position window | MAC share |
| --- | ---: | ---: | ---: |
| Spatial encoder | 3,352,576 | 858,259,456 | 96.0082% |
| Temporal fusion | 16,384 | 4,194,304 | 0.4692% |
| TCN | 122,880 | 31,457,280 | 3.5189% |
| Classification head | 128 | 32,768 | 0.0037% |
| **Total** | **3,491,968** | **893,943,808** | **100%** |

This is the convention in which a multiply-accumulate is one MAC and a multiply and an addition count as two FLOPs. Therefore the convolution/linear part contributes 6,983,936 FLOPs per processed input position or 1,787,887,616 FLOPs (approximately 1.788 GFLOPs in decimal units) per 256-position window. The estimate excludes normalization, pooling, activation, difference calculation, concatenation, mask operations, residual additions, sigmoid, postprocessing, input decoding and memory transfer. It describes the dense convolution/linear work of the specified design, including work at virtual/padding positions if dense processing is used.

### 9.3 Temporal halo overhead

A full window processes 256 positions but emits 131 real core positions (ignoring the truncated final core for this ratio). Hence:

    input positions / emitted core positions = 256 / 131
                                             = 1.9541984733
    MAC / emitted core position = 893,943,808 / 131
                                = 6,823,998.5344.

The estimated convolution/linear work is approximately 6.824 million MAC per emitted core position in a full window, or 13.648 MFLOPs using the stated convention. Treating 3.492 million MAC as the complete per-output-frame inference burden would overlook the halo. For short or final partial cores the work per retained real position can be higher. The initial streaming data buffer saves repeated decoding/storage of overlapping frames, not necessarily repeated neural spatial encoding. A later feature-caching or full-feature inference implementation could reduce duplicated neural computation, but would need separate correctness and memory measurements. It is not included as an already implemented optimization.

### 9.4 Parameter storage and individual tensor estimates

| Parameter memory assumption | Bytes | MiB (2^20 bytes) |
| --- | ---: | ---: |
| FP32 trainable parameters alone | 733,896 | 0.699898 |
| FP16 trainable parameters alone | 366,948 | 0.349949 |
| FP32 parameters + gradients + two Adam moment tensors | 2,935,584 | 2.799591 |

The third row is an illustrative estimator of four FP32 values per trainable parameter, not a selection or measurement of optimizer behavior. Extra state, temporary buffers, master weights, activation gradients, computational workspaces and framework allocator overhead are not included. Saved checkpoint file sizes may also differ from raw tensor payload.

The following individual tensors are calculated from the specified dense 256-position window and spatial shapes. They are not additive estimates of all live tensors in the model and are not peak GPU memory values.

| Batch size | uint8 input MiB | FP32 input MiB | FP32 stem output MiB | FP32 block-1 expansion MiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.6875 | 6.75 | 9 | 18 |
| 2 | 3.375 | 13.5 | 18 | 36 |
| 4 | 6.75 | 27 | 36 | 72 |
| 8 | 13.5 | 54 | 72 | 144 |
| 16 | 27 | 108 | 144 | 288 |

The stem tensor per window is 256 × 16 × 18 × 32; the first expansion tensor is 256 × 32 × 18 × 32. Training must retain or recompute multiple activations and intermediate states for backpropagation. The table shows why small parameter storage does not establish a small or known training VRAM peak. Keep batch size unset until GPU memory and throughput are measured. Hardware, precision, tensor layout, decoder scheduling, memory transfer, batch membership and framework behavior will affect the practical training/inference trade-off.

### 9.5 Reproducibility receipt

The original complexity calculation and the final rerun returned the same output (`UNCHANGED`) with SHA-256 `07e331e9fd5d52dec556aa23cb552a1f7e81051d18784f02974a5cbcac7aef2d`. The final run verified the parameter counts, convolution/linear MAC counts, context overhead and theoretical tensor memory. No real model latency, sustainable FPS, allocated GPU memory or comparison with the baselines was measured in this phase. Claims of lightweight efficiency must later include measured end-to-end and model-only performance under documented execution conditions.

## 10. Consolidated architecture specification (06.9)

The repository-level architecture specification is `docs/MODEL_ARCHITECTURE.md`. It contains a Mermaid flowchart, layer specification, temporal and supervision contracts, analytical results and validation limitations. The following text view conveys the same functional data flow without requiring Mermaid rendering:

```text
RGB window [B,256,3,36,64]         uint8 → float32 normalization
                |
 Shared frame-wise 2D encoder    stem + five inverted residual blocks
                |
 Global pooling and projection   [B,256,128]
                |
        +-------+-------+
        |               |
     e_t       abs(e_t - e_(t-1))  valid adjacent real-frame differences
        |               |
        +-------+-------+
                |
 Concatenate and project         256 → 64 channels
                |
 Noncausal residual TCN           dilations 1,2,4,8,16
                |                 two kernel-3 convolutions per block
                |                 intermediate masking of virtual positions
 Linear classification head       [B,256,2] independent logits
        +-------+-------+
        |               |
 Hard-cut sigmoid   Gradual sigmoid
        |               |
        +-------+-------+
                |
 Real-core extraction and stitching [N,2] per-video probabilities
                |
 Whole-video temporal event decoding
                |
 Hard-cut and gradual closed frame intervals
```

During training, the two logits also feed the masked classification loss through the Phase 05 frame-level target and supervision interface. Postprocessing is not part of the differentiable training objective. The detailed configuration determines the initial normalization, activation, mask and shape choices; the diagram is a functional overview, not a fully enumerated execution graph. The Mermaid document was created and checksum-verified on the cluster; visual rendering in a Markdown preview has not been independently recorded.

### 10.1 Versioned configuration

`configs/model/lightweight_sbd_v1.json` is the consolidated descriptor. It explicitly records:

- Architecture version `v1` and configuration status `validated_design_candidate`.
- `implementation_status: not_started`, `training_initialization: from_scratch` and `inference_mode: offline_noncausal`.
- Seven component configuration paths and SHA-256 digests, the Phase 05 pipeline configuration and the architecture document.
- Input/output tensor shapes, channel meanings, temporal feature dimensions, raw/feature receptive fields and the left/core/right window partition.
- Analytical complexity, including kernel/normalization/bias breakdown, MAC/FLOP convention and context overhead.
- Supplemental supervision disabled for the primary training candidate, batch size unset and no final training configuration or thresholds selected.
- No test-set results used for model selection and `automatic_runtime_configuration: false`.

The descriptor is a provenance and architecture specification, not yet an automatic model loader. The proposed component values were checked mathematically and through numerical references where applicable; they do not imply that actual PyTorch layers are already constructed from these files. Runtime integration must validate the configuration values, actual module graph and checksum assumptions. Any changed architecture or preprocessing defaults require versioning and revalidation of the affected contract.

### 10.2 Artifact checksum inventory

The following digests were transcribed from the author's final cluster output and agree with the consolidated descriptor's reported references. The remote source file bytes have not been independently retrieved by the report writer.

| Repository path | SHA-256 |
| --- | --- |
| `configs/model/spatial_encoder_v1.json` | `94da5090a9687664f5a33d76109dab8bc239a861b38b8eaf577524fb3b328a41` |
| `configs/model/temporal_fusion_v1.json` | `4f2cdf9b37cc6d90f5ea70ad59ebc73e34ffad0355d69c970aa5a804db267399` |
| `configs/model/temporal_tcn_v1.json` | `5f8f4a28e6f782d5f5e1e1b804574403a3a90de173088a9e8e7a6d4b25c0ecc3` |
| `configs/model/classification_loss_v1.json` | `57d9986f5312940a40817e92057cb1ddcaaebe865f38952ded65b51c4f79f891` |
| `configs/model/boundary_validation_v1.json` | `79b59c3cb2f8299c430004d295f522dfef9775f9fe8c5b35cc565f4aeb6e1c9b` |
| `configs/model/transition_postprocessing_v1.json` | `eedbd7ffb61d023ef5ee9fbdeb7d3a7eec6b7cd3cb12125a5debaeb49db03800` |
| `configs/model/model_complexity_v1.json` | `07e331e9fd5d52dec556aa23cb552a1f7e81051d18784f02974a5cbcac7aef2d` |
| `configs/model/lightweight_sbd_v1.json` | `2a2b242daf74464cd65dda9d802049819a3fb0db713fb1a9ee7de672ce7790d0` |
| `docs/MODEL_ARCHITECTURE.md` | `052fd70927f73ee308c61e1798b61d84a6be04b11ea363849c541d41cf383046` |
| `scripts/inference/validate_temporal_boundary_reference.py` | `89c7a00da29aeb2259bce826d1789175a7d149ea2d864bb5be44ad0faf67f7ca` |
| `scripts/inference/validate_transition_postprocessing_reference.py` | `07a2dfa89e8eadfb8f07f030c8fde7ca9bd1675286d6e3d786f1d2da53f36a46` |
| `scripts/training/analyze_model_complexity.py` | `70d957b04dd49194d25dd34d8d0c86da740ebe7a6d49e5dc79fa22484d8f55d5` |

The preceding Phase 05 preprocessing descriptor remained unchanged at `9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92`. The model complexity output remained byte-identical after regeneration. All nine direct descriptor references (seven components, one preprocessing configuration and one architecture document) passed the closure integrity check.

## 11. Final preliminary validation and preservation (06.10)

### 11.1 Reproducible reference rerun

The author executed the final preliminary closure check on the cluster from the project root. With `PYTHONPATH` pointing to the existing `src` tree and bytecode generation disabled, the persistent Phase 06 checks can be rerun as follows:

```bash
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1

micromamba run -n sbd-ml python \
    scripts/inference/validate_temporal_boundary_reference.py

micromamba run -n sbd-ml python \
    scripts/inference/validate_transition_postprocessing_reference.py

python3 scripts/training/analyze_model_complexity.py

micromamba run -n sbd-ml python \
    -m unittest discover -s tests/unit -q
```

The first two are reference scripts, not the actual production inference implementation or evaluator. The third script reproduces the analytical arithmetic based on the specified design constants. The final command runs the existing regression suite covering acquisition and preprocessing. Earlier standalone spatial/fusion/loss analytical checks are documented by their original terminal output and formulas; they were not introduced as new permanent unittest modules in this phase. The three persistent scripts and versioned specifications are the intended Phase 06 code/configuration deliverables.

### 11.2 Recorded outcomes

| Check | Observed outcome |
| --- | --- |
| Expected starting commit | PASS, `a76a2465562b10ad09b2f4ee6e1ced53ef0bf651` |
| All consolidated descriptor references | PASS |
| Temporal full/chunked numerical equivalence | PASS, eight sequence lengths |
| Disjoint global core coverage | PASS in synthetic reference |
| Unmasked negative control | Boundary discrepancy exposed |
| Event decoding reference | PASS, nine checks |
| Analytical complexity output reproduction | PASS, unchanged |
| Prior acquisition and preprocessing regression | PASS, 148/148 |
| Prior six phase reports | SHA-256 values unchanged |
| Previous project tracked state | Reported `## master`, no tracked/untracked status changes shown |
| Preliminary closure validation | PASS |

The final unit-test regression output was `Ran 148 tests in 0.195s` followed by `OK`. The accompanying `gzip: stdin: invalid compressed data--crc error` is consistent with the previously documented intentional corrupt-gzip negative test in `test_extract_clipshots.py`; it did not cause a unit-test failure. These 148 executed unit tests are the 21 earlier extraction tests and 127 Phase 05 unit tests. Do not count the eight temporal sequence lengths and nine postprocessing reference checks as additional model unit tests or imply that 165 framework tests ran. No real neural model, gradient check, accelerator test or baseline comparison is included in the unit-suite result.

### 11.3 Previous report preservation

| Previously committed report | SHA-256 verified in final output |
| --- | --- |
| `docs/phases/00_cluster_resource_audit.md` | `d17616a0ac26bd87932c89fd681372d321d9525c6032337721d14207064b1857` |
| `docs/phases/01_repository_initialization.md` | `0cde641060fe28035f49d7cc39a46d8d9fb80801bd1372970c6ebcc891f7ca73` |
| `docs/phases/02_state_of_the_art.md` | `f3c9e7e5b853c337609fafb276b1259294f6d8899210fc5461b7b9107f2b4019` |
| `docs/phases/03_dataset_acquisition.md` | `0deb7ddf67dc26a2a9fb8288e13dd6f38cb53c55757cf1085007d751dc91aa48` |
| `docs/phases/04_dataset_analysis.md` | `5c6283371968b769326978a289daa46a3b8faf817c085e5e376190bfa9dd763d` |
| `docs/phases/05_data_preprocessing.md` | `c841275d1c772a7f2205032984e68b3bc864cfbc615ecfb8e9e89cd76b282adb` |

The separate previous repository at `$HOME/projects/shot-boundary-detection` was checked against its established checkpoint `94c8715ce34d022482e9e1f4ffc0dbf2e96dda90` and returned `## master` at the final status check. This verifies the reported Git checkpoint and ordinary status, not every ignored file or untracked external data byte. No modification of the previous repository or source videos was part of the intended scope.

### 11.4 Intended repository closure scope

The status snapshot before the report import listed 12 intentional new files: eight model configurations, one architecture document, two reference inference scripts and one analytical complexity script. These are precisely the paths in Section 10.2. The report and four coordination-document updates (README, roadmap, decision register and status) are additional intended closure files. No new training job, environment installation, model package, trained checkpoint, baseline output, data cache or test result archive should be introduced into the phase commit. No persistent Slurm job script was required for this lightweight design/reference phase. Continue to retain the ignored runtime artifacts and original dataset outside the Git repository.

## 12. Design decisions and reservations

### 12.1 Decisions to reconcile with the decision register

The following are proposed entries or refinements to be reconciled with the current register (D001–D068 at the starting checkpoint). Assign new identifiers only when updating the actual current file. These decisions select an initial design candidate, not an experimentally frozen model.

1. Adopt the shared 2D inverted residual frame encoder with independent spatial normalization, global pooling and a 128-dimensional embedding, without pretrained initialization for the custom detector.
2. Use explicit absolute differences between adjacent real-frame embeddings, concatenate with the embedding and project to 64 features; retain the embedding-only path as a controlled ablation.
3. Adopt five noncausal 64-channel residual temporal blocks with two kernel-3 convolutions per block and dilations 1/2/4/8/16. Match the 126-frame raw dependency to the existing 63/131/62 window policy.
4. Adopt independent hard/gradual logits and masked BCE-with-logits, channel-wise effective-supervision means, active-channel reduction, all-masked update exclusion and an initial sqrt(N/P) positive-weight policy; keep supplemental training loss disabled in the primary candidate.
5. Require intermediate temporal masking and full-video versus stitched-window numerical equivalence as model correctness gates, beyond the existing synthetic design reference.
6. Reconstruct valid complete-video event intervals using deterministic hard-run peaks, gradual arrival runs, a documented conflict policy and development-only threshold calibration. Retain the common one-to-one evaluation and final freeze requirements as separate proposals until implementation and validation.
7. Record the analytical complexity and the checksum-pinned consolidated candidate architecture; distinguish static specifications from runtime configuration and measured efficiency. Keep batch size and final settings open pending model integration.

The prior instructor-approval prerequisite must remain accurately described. Do not infer received academic approval from the design work, the author proceeding in previous phases or the success of the reference tests. If the project advances under a scoped author decision, record the scope explicitly in the coordination documents.

### 12.2 Reservations and required follow-up gates

| Area | Remaining issue or test gate |
| --- | --- |
| Instructor response | Approval remains unconfirmed; reconcile scope before substantive model development. |
| Architecture | No actual model graph, trained weights or real-data logits have been produced. Parameter counts are analytical. |
| Spatial candidate | 64 × 36 chosen from prior development geometry/efficiency considerations, not accuracy; global pooling and downsampling may lose cues. Alternative resolutions require controlled validation. |
| TCN and masking | Synthetic float64 reduced-width reference passed; full-model PyTorch behavior, frame independence, virtual masking and real-video boundary equivalence remain unverified. |
| Training objective | Reference scalar loss checks passed; PyTorch gradients, exact mask exclusion, mixed precision, optimizer update skipping and effective-supervision reduction require tests. |
| Class imbalance | Initial sqrt(N/P) weights are untuned; sampling and weighting interactions require validation. |
| Supplemental supervision | Positive-only pipeline valid at the data level; separate auxiliary loss and its weighting/generalization remain untested. |
| Postprocessing | Synthetic geometry checks passed; real model outputs, score calibration, consecutive hard-cut collapse and hard/gradual conflicts need development validation. |
| Evaluation | One-to-one event matching, baseline compatibility, metric edge cases and final comparison protocol not implemented or frozen here. |
| Performance | Theoretical MAC and tensor sizes exclude actual GPU runtime and peak memory; batch size, precision, parallelism and repeated-epoch throughput remain open. |
| Runtime configuration | Descriptor is a pinned reference, not yet automatically driving model initialization. Actual config schema enforcement and artifact provenance must be implemented. |
| Data integrity limitations | Source zero-byte exclusion, weak negatives, excluded contradictory duplicates and unresolved recoded/visual duplicate leakage remain as previously documented. |
| Environments | PyTorch GPU execution and separate TensorFlow baseline GPU execution still require verification. The previous accelerator and personal quota limitations remain. |
| Reproducibility | Some earlier design checks were inline terminal references; full framework-level tests and reproducible execution entrypoints should be added in implementation. |
| Repository and publication | Remote and license decisions, baseline licenses and redistribution constraints remain subject to the existing decision register. |

## 13. Completion criteria and transition to implementation

The substantive design objectives in the roadmap have been met at the level of an initial, explicitly specified candidate: the spatial and temporal network, input/output shapes, receptive field, loss, postprocessing, complexity estimate and consolidated configuration are documented. Numerical references established the intended boundary behavior and decoding geometry, and the pre-existing 148-test regression passed. The phase may be recorded as **COMPLETED WITH RESERVATIONS** once this report is imported and the coordination documents are reconciled and committed.

The phase does not establish a working trained model. Phase 07 — Model Implementation should remain pending until the relevant project gate is satisfied or explicitly scoped by the author. Recommended implementation order:

1. Verify the framework environment and Slurm resource assumptions without altering the existing preprocessing environment unnecessarily.
2. Implement the shared spatial encoder and its exact shape, normalization, residual and parameter contracts; independently test channel order and frame independence.
3. Implement difference fusion, the residual TCN, intermediate masks and the two-logit classification head, matching or explicitly versioning the architecture descriptor.
4. Verify actual parameter counts and temporal dependency behavior; compare full-sequence and chunked real-core logits using identical weights in evaluation mode, including boundary and negative cases.
5. Implement masked loss with real framework autograd and test unknown labels, inactive channels, all-masked batches, nonfinite behavior and optimizer-step control.
6. Integrate the existing dataset interface, tensor transfer and normalization. Test data provenance, batch layout, masks, partial batches and role isolation.
7. Perform scoped execution and memory/throughput smoke checks before choosing batch size or launching a primary training experiment. Separate implementation correctness from training optimization and final evaluation.
8. Keep the official test collection out of development selection and preserve the common evaluation freeze and baseline comparison as future roadmap work.

### Closure procedure

Before committing, import this report into `docs/phases/06_architecture_design.md`, verify its SHA-256 digest and all prior report digests, recheck the 12 design artifacts and starting checkpoint, reconcile README, roadmap, decision and status documents, stage only intended phase files and verify the resulting Git checkpoint and working tree. Preserve the previous project checkpoint. No final Git commit identifier is recorded here because closure had not yet been performed when this report was prepared.

---

**Evidence basis:** Phase 02 preliminary design and literature analysis, Phase 04 development split and supervision policies, Phase 05 preprocessing report, and the author's user-supplied cluster terminal outputs dated December 21, 2026: spatial and fusion analytical checks, temporal receptive-field check, numerical loss reference, full/chunked boundary reference, nine postprocessing checks, complexity calculation, consolidated configuration inventory and final 148-test regression with artifact digests. All cluster commands were executed by the author; this report summarizes the supplied evidence and does not claim independent cluster access or an independent execution of those commands by the report writer.
