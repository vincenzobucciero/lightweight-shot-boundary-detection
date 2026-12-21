# Phase 07 — Model Implementation

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Execution date:** 2026-12-21  
**Repository:** `lightweight-shot-boundary-detection` (branch `main`)  
**Starting checkpoint:** `ca3668da83648d284b53a15dbcfda4ae2e8bcf14` — Complete Phase 06 lightweight model architecture design  
**Status:** Initial PyTorch implementation and synthetic CPU/CUDA validation completed; completion with reservations recommended. Report import, coordination-document reconciliation and Git closure remain pending.

## 1. Objective, scope and scientific safeguards

This phase implements the original lightweight shot boundary detector defined in Phase 06 as a trainable PyTorch neural network. It converts the analytical architecture into executable components, validates the configuration-to-model correspondence, implements masked supervised loss and establishes that the complete computation graph can execute on the available Slurm GPU allocation. The initial candidate remains a shared spatial encoder with explicit adjacent-frame embedding differences, a noncausal residual temporal convolutional network and two independent frame-level logits, one for hard cuts and one for gradual transitions.

The intended comparison remains one custom trained detector versus PySceneDetect and pretrained TransNetV2 on the validated ClipShots evaluation collection, after the common evaluation protocol and experimental choices have been frozen. The implementation is not a reproduction of either baseline and does not establish detection quality, novel published methodology, superiority, hardware efficiency relative to other detectors or final architectural optimality.

The instructor response to the revised project proposal remained outstanding. The author explicitly authorized proceeding with Phase 07, limited to model implementation and smoke tests, without starting complete training. This is a scoped author decision, not received instructor approval; the instructor-approval prerequisite must remain accurately recorded. Further substantive experimental work remains subject to the recorded project gates and any explicit subsequent authorization. Earlier scoped author decisions concerning acquisition, analysis and preprocessing remain historical context, not a blanket authorization for every later phase.

No training epoch, optimizer update, pretrained custom-model weight download, hyperparameter selection on test performance, final-test inference, or final-test scoring was performed. All model forward/backward tests in this phase used synthetic inputs. The prior 148-unit-test suite exercises acquisition/preprocessing behavior, including synthetic fixture handling; it does not represent 148 neural network training tests. The full official test set of 500 videos is still preserved for the planned final comparison.

### 1.1 Roadmap activities and scope

| Step | Activity | Result |
| --- | --- | --- |
| 07.1 | Dedicated PyTorch environment | Installed and validated on a V100 allocation |
| 07.2 | Python package organization | Editable installation and package imports passed |
| 07.3 | Spatial encoder | Actual shapes, trainable parameters, MAC derivation, normalization scope and gradients verified |
| 07.4 | Temporal feature fusion | Adjacent real-frame differences and projection validated |
| 07.5 | Temporal convolutional network | Dilations, intermediate masking, TCN equivalence and gradients validated |
| 07.6 | Classification head and masked loss | Independent logits, weighted loss, masks and gradient tests passed |
| 07.7 | Model integration | Complete synthetic CPU forward/backward graph passed |
| 07.8 | Configuration handling | Checksum-verified v1 configuration loader and construction passed, including negative controls |
| 07.9 | Complete GPU validation | Full/chunked numerical equivalence, CUDA loss/backward and memory observations passed |
| 07.10 | Report and repository closure | Preliminary regression and artifact inventory passed; documentation and commit pending |

## 2. Source snapshot and implementation contract

The Phase 05 candidate preprocessing pipeline produces display-aware RGB frames at 64 × 36, preserves decoded presentation order, and emits contiguous uint8 BTCHW windows with separate input, core and per-channel supervision masks, global frame indices and explicit video identities. The Phase 06 contract fixes an initial 256-position input with 63 positions of left context, 131 disjoint core positions and 62 positions of right context. The temporal network is offline and noncausal; right context is required and zero-latency online detection is not claimed.

| Role | Active videos | Decoded frames | Eligible development windows |
| --- | ---: | ---: | ---: |
| Training | 3,273 | 21,108,285 | 162,717 |
| Validation | 364 | 2,341,034 | 18,049 |
| Supplemental | 1,752 | 5,871,911 | 7,358 |
| Official test | 500 | 3,241,806 | Not indexed for development supervision |

These are historical validated counts, not evidence that these videos were processed through the implemented neural model in Phase 07. The dataset remains external to Git at `$HOME/datasets/clipshots`. The external source inventory includes a preserved unavailable zero-byte identity; the official test collection remains intact.

| Historical provenance artifact | SHA-256 |
| --- | --- |
| `manifests/dataset_manifest.jsonl` | `f29ca229376f2e6166fec60267ce044235451d910cbca74fee2430de02c2dd00` |
| `manifests/development_split_v1.jsonl` | `1edf983cb60c1f8228895ea8ac2990d4706cff6289b0e4431ecfc076cf3e3fff` |
| `manifests/development_window_index_v1.jsonl` | `e6736ea0b04e91909b9e32952b80790424b820fe15b8c0c70cea5531d7134316` |
| `audit/target_coverage_v1_summary.json` | `b5c79628797f3fdbbc9beb00a3c78977be24506500b3388678cfe544a0b2c87f` |
| `configs/dataset/clipshots_pipeline_v1.json` | `9c9f41f4b7c5e1ad8806d644a72270bf94c11e92a5dae3a5688a2ae1cbf66f92` |
| `configs/model/lightweight_sbd_v1.json` | `2a2b242daf74464cd65dda9d802049819a3fb0db713fb1a9ee7de672ce7790d0` |

The first four paths are relative to the external dataset root. Their values are carried forward from Phases 04–06; no independent dataset-wide hash or video decoding rerun was undertaken here. The runtime model configuration checks the repository-level preprocessing descriptor and its compatibility with the model, not the physical dataset or the annotation and window-index contents on every initialization.

### 2.1 Architecture overview

```text
RGB frames [B,T,3,36,64]         uint8 or normalized float32
      |
      | cast uint8 to float32 / 255; isolate virtual frames
      v
Shared spatial CNN               independent frame processing
      |
      v
Embeddings [B,T,128]             masked at virtual positions
      |                 |
      |                 +----- absolute adjacent-embedding differences
      |                        only consecutive real frame indices
      +----------------------- concatenate [B,T,256]
                               |
                               v
                         Linear + LayerNorm + ReLU6
                         temporal features [B,T,64]
                               |
                               v
                         5 noncausal residual TCN blocks
                         dilation 1, 2, 4, 8, 16
                         intermediate virtual-position masking
                               |
                               v
                         Linear classification head
                         logits [B,T,2]
                               |
                +--------------+---------------+
                |                              |
         masked BCE-with-logits         later inference:
         training supervision           stitch real core logits,
                                        sigmoid, event decoding
```

The two output channels are not a two-class softmax: each is a binary logit. A real input position is not automatically a supervised training position. The input mask protects spatial/temporal computation; the supervision mask defines the effective objective; the core mask controls real-core membership for window reconstruction and loss selection. The model accepts temporal lengths other than 256 for full-sequence reference validation. The operational window policy is governed separately by the preprocessing contract.

## 3. Dedicated PyTorch environment (07.1)

### 3.1 Environment selection

A dedicated micromamba environment named `sbd-torch` was created rather than modifying the existing `sbd-ml` preprocessing environment or the previous project. Phase 05 used `sbd-ml` with Python 3.10.22, NumPy 2.2.6, OpenCV 4.12.0 and FFmpeg 9.0.2. The new environment provides the framework and its CUDA dependencies for model implementation; multimedia decoding dependencies were not installed and integration with the existing actual-video pipeline remains a future gate.

| Component | Selected / observed value |
| --- | --- |
| Environment | `sbd-torch` |
| Python | 3.10.22 |
| Python executable | `$HOME/.micromamba/envs/sbd-torch/bin/python` |
| NumPy | 2.2.6 |
| PyTorch | 2.14.1+cu126 |
| Compiled CUDA | 12.6 |
| cuDNN runtime code | 91002 |
| NVIDIA driver on gn01 | 570.86.10 |
| GPU on observed allocation | Tesla V100-SXM2-32GB |
| GPU compute capability | (7, 0), Volta |
| Compiled architectures reported | sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90 |

The chosen wheel series preserves support for the available Volta GPU. Selection considered the PyTorch notice concerning the planned discontinuation of CUDA 12.6 wheels from PyTorch 2.15, the published CUDA 12.6 wheel inventory and the NVIDIA driver compatibility matrix. The decisive evidence is the successful application-specific GPU execution below, not compatibility inferred solely from version labels. No claim is made about every other node, GPU, future PyTorch release or precision mode.

Reference sources consulted during environment selection (recorded provenance):

- PyTorch developer notice: <https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432>
- PyTorch installation versions: <https://pytorch.org/get-started/previous-versions/>
- Published CUDA 12.6 wheel index: <https://download.pytorch.org/whl/cu126/torch/>
- NVIDIA driver and CUDA toolkit architecture matrix: <https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html>

The environment definition and installer are stored under `environments/`. The initial installer and dependency validation completed on 2026-12-21 at 16:17:33 CET. The initial import and compiled-CUDA checks passed, followed by a separate GPU job. The environment intentionally does not require torchvision or torchaudio for this implementation.

### 3.2 Dependency provenance and reproducibility

`environments/sbd-torch.yml` declares the framework environment's Python and NumPy basis. `requirements-torch-cu126.txt` selects the exact CUDA-enabled PyTorch build via the wheel index and `create_sbd_torch.sh` records the environment creation procedure. The conda explicit inventory captures resolved conda package builds, while the pip inventory captures the observed installed distribution versions after the initial framework installation and before the subsequent editable repository package installation. The pip inventory is evidence of an observed environment, not by itself a complete hash-locked rebuild specification.

The reported pip inventory includes:

| Distribution | Version |
| --- | --- |
| torch | 2.14.1+cu126 |
| numpy | 2.2.6 |
| triton | 3.8.0 |
| nvidia-cublas-cu12 | 12.6.4.1 |
| nvidia-cuda-cupti-cu12 | 12.6.80 |
| nvidia-cuda-nvrtc-cu12 | 12.6.85 |
| nvidia-cuda-runtime-cu12 | 12.6.77 |
| nvidia-cudnn-cu12 | 9.10.2.21 |
| nvidia-cufft-cu12 | 11.3.0.4 |
| nvidia-cufile-cu12 | 1.11.1.6 |
| nvidia-curand-cu12 | 10.3.7.77 |
| nvidia-cusolver-cu12 | 11.7.1.2 |
| nvidia-cusparse-cu12 | 12.5.4.2 |
| nvidia-cusparselt-cu12 | 0.7.1 |
| nvidia-nccl-cu12 | 2.29.3 |
| nvidia-nvjitlink-cu12 | 12.9.86 |
| nvidia-nvshmem-cu12 | 3.4.5 |
| nvidia-nvtx-cu12 | 12.6.77 |

Both the original and the final reported `pip check` returned "No broken requirements found." This establishes installed dependency consistency as reported by pip; it does not prove a future clean rebuild or that every installed CUDA library is used or validated.

### 3.3 Initial GPU environment smoke test

The first persistent GPU validation entrypoints are `scripts/training/validate_torch_gpu.py` and `slurm/training/validate_torch_gpu.sbatch`. The test ran under Slurm job 36560 on `gn01.e4.cluster`, from 16:20:01 to 16:20:09 CET, using one allocated GPU. The reported NVIDIA memory capacity was 32,768 MiB; PyTorch reported 31.7325439453125 GiB, corresponding to 32,494.125 MiB. The two measurements use different reporting interfaces.

| Validation | Result |
| --- | --- |
| GPU visibility and native Volta architecture | PASS |
| CPU/GPU matrix result equivalence | PASS |
| NumPy to CUDA tensor transfer | PASS |
| Spatial convolution, depthwise convolution and GroupNorm | PASS; synthetic feature shape (64, 64) |
| Dilated temporal convolution and LayerNorm | PASS; synthetic logits (1, 64, 2) |
| Backward and parameter gradients | PASS; 12 parameter tensors with gradients |
| Synthetic loss | 0.5386815667152405 |
| Observed allocated memory | 18.08642578125 MiB |
| Observed peak allocated memory | 33.83984375 MiB |

The initial evidence is consolidated in `environments/sbd-torch-gpu-validation.json`. This job validated the framework's required operations, not the complete detector. The complete-model test is presented in Section 10.

During separate CPU backward smoke tests on the front-end node, PyTorch emitted a CUDA initialization warning indicating a stub driver library (error 34), even with `CUDA_VISIBLE_DEVICES=""`. The CPU tests still reached their success summaries and the actual GPU jobs subsequently succeeded on the allocated compute node. This warning is documented rather than suppressed or interpreted as a working front-end GPU. No global CUDA library path or cluster driver modification was made. GPU-dependent operations should continue to execute under allocated Slurm resources.

## 4. Python package and reusable modules (07.2)

The implementation adopts the existing `src/` layout. The package is named `shot_detection`; the distribution metadata is in `pyproject.toml`, version 0.1.0, with Python 3.10 or later and the initial NumPy/PyTorch dependency constraints. Editable installation was performed in `sbd-torch` without resolving new dependencies or creating a separate build-isolation environment:

```bash
micromamba run -n sbd-torch python -m pip install \
    --no-deps --no-build-isolation -e .
```

The installation resolved `shot_detection.__file__` to `$HOME/projects/lightweight-shot-boundary-detection/src/shot_detection/__init__.py`. Imports of `shot_detection.data`, `shot_detection.models`, `shot_detection.training`, `shot_detection.inference`, `shot_detection.evaluation` and `shot_detection.utils` passed. The package initializers make the current organization explicit without treating the inference/evaluation placeholders as completed functionality.

```text
src/shot_detection/
  __init__.py
  data/                        existing Phase 05 data implementation
    __init__.py
  models/
    __init__.py
    spatial_encoder.py
    temporal_fusion.py
    temporal_tcn.py
    classification_head.py
    lightweight_sbd.py
    configuration.py
  training/
    __init__.py
    losses.py
  inference/
    __init__.py
  evaluation/
    __init__.py
  utils/
    __init__.py
```

The model modules do not import video decoding dependencies, and use of the package namespace alone does not require the preprocessing tests to initialize PyTorch. The final regression suite therefore remains executable in `sbd-ml`. The package does not yet include a complete training CLI or deployed inference command. Local installation metadata such as generated egg-info does not appear in the intended Git inventory.

## 5. Shared spatial encoder (07.3)

### 5.1 Implemented architecture

`src/shot_detection/models/spatial_encoder.py` implements `InvertedResidualBlock` and `SpatialEncoder`. The design is frame-wise: temporal positions are treated as independent examples for shared spatial computation, with no BatchNorm statistics coupled across videos or temporal positions.

The stem is a bias-free 3 × 3 convolution, stride 2, padding 1, mapping 3 channels to 16, followed by affine GroupNorm with eight groups and ReLU6. Each inverted residual block expands channels by a factor of two, applies a kernel-3 depthwise convolution and projects to the output channels using pointwise convolutions. GroupNorm follows convolution stages; ReLU6 follows expansion and depthwise stages; the linear projection avoids an additional projection activation. Residual addition is used only when stride is one and channels match. The design uses no convolution bias.

| Stage | Output channels, height, width | Kernel weights | Convolution MACs/frame | Residual |
| --- | --- | ---: | ---: | --- |
| Stem | (16, 18, 32) | 432 | 248,832 | No |
| Block 1 | (16, 18, 32) | 1,312 | 755,712 | Yes |
| Block 2 | (32, 9, 16) | 1,824 | 483,840 | No |
| Block 3 | (32, 9, 16) | 4,672 | 672,768 | Yes |
| Block 4 | (64, 5, 8) | 6,720 | 481,792 | No |
| Block 5 | (64, 5, 8) | 17,536 | 701,440 | Yes |
| Global adaptive average pooling | (64, 1, 1) | 0 | Not included in MAC convention | No |
| Linear embedding | (128,) | 8,192 | 8,192 | No |

The final embedding uses a bias-free 64-to-128 linear projection followed by affine LayerNorm. The GroupNorm and LayerNorm epsilons are 1e-5. Normalization is frame-local. Virtual inputs are replaced with zeros before encoding, and virtual embeddings are explicitly set to zero afterwards. This handles padded positions even if their input values are deliberately contaminated. It does not assert that NaN values in real input frames should be accepted.

### 5.2 Validation evidence

The persistent validation script `scripts/training/validate_spatial_encoder.py` reported:

| Quantity | Observed value |
| --- | ---: |
| Kernel weights | 40,688 |
| GroupNorm parameters | 1,728 |
| LayerNorm parameters | 256 |
| Trainable parameters | 42,672 |
| Convolution/linear MACs inferred from executed layer shapes per frame | 3,352,576 |
| Output embedding shape | (2, 3, 128) |

All stage shapes matched the Phase 06 analytical specification. Perturbing neighboring frames did not change the embedding of the tested real frame. Virtual embeddings were zero, invalid virtual input values were isolated, trainable parameter gradients were finite and virtual positions received no input gradients. These checks support the frame-independence and masking contract. They do not measure feature quality, learned invariance, model robustness on real footage or spatial-resolution accuracy tradeoffs.

## 6. Temporal fusion (07.4)

### 6.1 Difference construction

`src/shot_detection/models/temporal_fusion.py` implements `compute_temporal_differences` and `TemporalFeatureFusion`. Let `e[t]` be the spatial embedding of position t. Let `m[t]` indicate real input and `i[t]` be its global decoded frame index (negative sentinel for virtual positions). The difference vector is the elementwise absolute difference `abs(e[t] - e[t-1])` only when both positions are real, the indices are nonnegative, and `i[t] = i[t-1]+1`. Otherwise the difference is zero. The first local position has no predecessor and its difference is zero. Batch rows are processed independently; correct single-video identity grouping remains a caller responsibility.

The embedding and difference are concatenated to 256 features per temporal position. A bias-free linear projection maps 256 to 64 features, followed by per-timestep affine LayerNorm (epsilon 1e-5), ReLU6 and explicit virtual-output masking. This introduces a learned change representation without external baseline outputs or precomputed hand-designed shot scores.

### 6.2 Validation evidence

For the synthetic index sequence `[-1, 0, 1, 2, -1]`, the observed two-dimensional example difference vectors were `[[0,0],[0,0],[3,4],[0,2],[0,0]]`. The test also verified that nonconsecutive indices do not produce a difference.

| Quantity | Observed value |
| --- | ---: |
| Projection weights | 16,384 |
| LayerNorm parameters | 128 |
| Trainable parameters | 16,512 |
| Projection MACs per position | 16,384 |
| Input shape | (2, 256, 128) |
| Output shape | (2, 256, 64) |

Internal window features agreed with the corresponding full-sequence fusion features after accounting for the missing predecessor at the leftmost local position. Single-frame input, virtual-position isolation, finite gradients and virtual-gradient exclusion passed. These checks are recorded by `scripts/training/validate_temporal_fusion.py`. The embedding-only ablation remains a design candidate; it has not been implemented through the fixed v1 configuration loader or evaluated.

## 7. Noncausal temporal convolutional network (07.5)

`src/shot_detection/models/temporal_tcn.py` implements `TemporalResidualBlock` and `TemporalConvolutionalNetwork`. The five residual blocks each use two bias-free 64-to-64 temporal convolutions of kernel size three, stride one, symmetric dilation-dependent zero padding. LayerNorm operates over channels independently at each timestep. The first convolution stage uses LayerNorm and ReLU6; the second is normalized before the residual addition; ReLU6 follows the addition. Virtual inputs and intermediate stage outputs are masked, preventing signal generated by normalization, nonlinearities and neighboring real positions from re-entering the real sequence via padded positions. This is essential to reproduce natural full-sequence boundary conditions rather than merely masking output logits.

| Block | Dilation | Padding per convolution | Feature receptive field after block | Actual trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 5 | 24,832 |
| 2 | 2 | 2 | 13 | 24,832 |
| 3 | 4 | 4 | 29 | 24,832 |
| 4 | 8 | 8 | 61 | 24,832 |
| 5 | 16 | 16 | 125 | 24,832 |

Each block has two convolution kernels with 64 × 64 × 3 weights and two affine LayerNorms over 64 features. Thus 122,880 convolution weights and 1,280 trainable normalization parameters yield 124,160 trainable parameters. Spatial and temporal dimensions are handled explicitly: temporal features are exposed as BTC, transposed to BCT for convolution, and returned to BTC for per-position operations.

The feature receptive field is 1 + 4(1 + 2 + 4 + 8 + 16) = 125 positions, with offsets −62 through +62. Adjacent-frame differences add one required raw-frame position on the left, yielding −63 through +62, a 126-position raw-frame dependency. A window of 256 positions therefore has a maximum disjoint core of 131 positions with left/right halos of 63/62.

### 7.1 Actual TCN CPU checks

The validation script `scripts/training/validate_temporal_tcn.py` observed (2, 256, 64) for both input and output, verified the implemented dilation schedule, actual parameter counts and gradient/mask behavior, and compared actual full-sequence versus stitched-window TCN features.

| Sequence length | Windows | Maximum absolute error | Result |
| ---: | ---: | ---: | --- |
| 1 | 1 | 1.192e-06 | PASS |
| 131 | 1 | 0 | PASS |
| 132 | 2 | 0 | PASS |
| 263 | 3 | 0 | PASS |

These are floating-point equivalence checks using the design tolerance absolute 1e-5 and relative 1e-4. They are distinct from the reduced-width NumPy float64 reference in Phase 06 and distinct from the complete GPU model checks in Section 10. Virtual positions remained zero after the tested computation and did not receive unwanted gradients. No dropout or temporal downsampling was introduced into this v1 implementation.

## 8. Classification head and masked objective (07.6)

### 8.1 Independent classifier

`src/shot_detection/models/classification_head.py` implements `ClassificationHead`, a shared per-timestep 64-to-2 affine linear map with bias. Its 128 kernel weights and two biases yield 130 trainable parameters. The output is a pair of raw logits, ordered hard cut then gradual transition. Separate sigmoid probabilities would be used at inference time; neither softmax nor sigmoid is applied before the BCE-with-logits training objective.

### 8.2 Supervision and initial class weighting

The primary objective is implemented by `MaskedBinaryCrossEntropy` in `src/shot_detection/training/losses.py`. The existing annotation policy is preserved: a hard cut [b,e] with e=b+1 marks the arrival frame e; a gradual interval marks positions b+1 through e inclusive. The first video frame and ambiguous invalid regions are excluded according to Phase 05. Unmarked positions in reference-based training/validation are weak reference negatives, not independently verified true negatives. Supplemental supervision is positive-only and not enabled in the primary candidate.

The weights originate exclusively from effective main-training supervision after masking, not from validation/test instances.

| Channel | Effective positive positions P | Effective negative positions N | sqrt(N/P) positive weight |
| --- | ---: | ---: | ---: |
| Hard cut | 104,250 | 20,998,749 | 14.192492695818565 |
| Gradual transition | 366,415 | 20,736,584 | 7.5228427797931525 |

For the set S_c of supervised positions for channel c, define the channel loss as the mean of stable binary cross entropy with logits over S_c, with positive factor w_c and negative factor 1. The final loss is the mean over only channels whose supervision set is nonempty. This avoids assigning a zero-valued channel contribution to an absent channel and unintentionally scaling down the remaining objective. The candidate weight schedule is fixed for the initial implementation but has not been optimized. Sampling and class-weight interactions, including possible calibration effects from weighted BCE, remain experimental questions.

Masking is applied before loss computation by selecting supervised logits and targets for each channel. Only selected targets need to be binary and unknown NaN positions are excluded before the numerical loss kernel. Masked input logits receive exactly zero loss gradient. The positive weight constants are stored as a non-trainable buffer and converted to the appropriate calculation dtype/device. If every channel is unsupervised, the loss module returns no loss (None); the future training loop must skip backward, optimizer and any inappropriate scheduler update according to the agreed update semantics. This phase did not implement or test an optimizer's response to that return value.

### 8.3 Actual CPU loss tests

`scripts/training/validate_classification_loss.py` observed output shape (2, 256, 2), 128 kernel weights and two bias parameters. The numerical weighted-loss fixture produced 2.419997417440223, exactly matching its reported analytical reference. The following distinct checks passed:

- Raw independent logit output without inappropriate normalization.
- Weighted masked BCE numerical agreement with the analytical calculation.
- Exactly zero gradients at masked logits; unknown NaN positions did not contaminate the loss.
- Exclusion of an inactive channel from the active-channel mean.
- Absence of supervised loss for an all-masked batch.
- Numerically stable loss and finite gradients for extreme finite logits.
- Unweighted positive-only supplemental loss reference.

The supplemental loss check is a reference primitive only. Supplemental scheduling, auxiliary-loss weighting, normalization across batches and actual combined primary/supplemental training are not implemented. Primary training must not run a standalone positive-only objective as though it had negative supervision.

## 9. Complete model and configuration handling (07.7–07.8)

### 9.1 Integrated model contract

`src/shot_detection/models/lightweight_sbd.py` defines `LightweightSBD`, wiring the spatial encoder, explicit temporal fusion, residual temporal network and classification head into one `torch.nn.Module`. The forward interface is:

```python
logits = model(frames, input_mask, frame_indices)
```

| Argument / result | Layout and meaning |
| --- | --- |
| frames | BTCHW (B,T,3,36,64), uint8 RGB or already-normalized float32 |
| input_mask | BT, boolean, true for real temporal positions |
| frame_indices | BT, int64, nonnegative global decoded indices for real frames and −1 for virtual frames |
| logits | BTC (B,T,2), raw independent classification outputs |

The forward method rejects mismatching shapes, empty batch/time dimensions, incorrect channel/resolution, incompatible dtype, mismatching devices and inconsistent sentinel/mask combinations. uint8 values are converted to float32 and divided by 255 inside the model. Float32 values are assumed already normalized, rather than range-checked on every call. The model does not itself enforce every application-level invariant, such as one video per batch row, unique global core coverage or the complete target provenance. Those are responsibilities of the data and inference/training interfaces.

Because the classification head has a bias, its logits need not be zero at virtual positions even though their temporal features are masked. Such positions are not consumed as real inference results or supervised labels. Do not treat the input mask as a substitute for the supervision or core mask.

The constructor retains a convenient fixed-v1 default and now also accepts explicit keyword settings for embedding dimension, temporal channels and dilation schedule. The current supported values are strictly constrained to 128, 64 and (1,2,4,8,16). This is not a general model generator; alternative spatial dimensions, fusion choices, dilations and class sets need an explicitly implemented and versioned variant.

### 9.2 Actual parameter inventory and CPU integration

| Module | Convolution/linear kernel weights | Normalization parameters | Bias parameters | Actual trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| Spatial encoder | 40,688 | 1,984 | 0 | 42,672 |
| Temporal fusion | 16,384 | 128 | 0 | 16,512 |
| Temporal network | 122,880 | 1,280 | 0 | 124,160 |
| Classification head | 128 | 0 | 2 | 130 |
| **Total** | **180,080** | **3,392** | **2** | **183,474** |

The per-component trainable counts and total were verified against the actual instantiated PyTorch graph. The analytical complexity convention from Phase 06 remains 3,491,968 convolution/linear MACs per input position, 893,943,808 per 256-position window, and 1,787,887,616 FLOPs per window if one MAC is counted as two FLOPs. These estimates omit normalization, activation, masking, data transfer and other operations. They should not be equated to measured accelerator FLOPs or overall runtime. The nominal context overhead is 256/131 ≈ 1.954 input positions per emitted core position for fully populated windows; short and partial windows have different effective overhead. The FP32 parameter payload is 733,896 bytes (approximately 0.700 MiB), not the GPU memory required for training.

The CPU integration script `scripts/training/validate_model_integration.py` reported:

- Actual total parameters: 183,474; feature receptive field 125; raw-frame receptive field 126.
- Input shape (2,8,3,36,64), output shape (2,8,2).
- Exact agreement between uint8 inputs and the equivalent float32 normalized inputs in the tested CPU fixture.
- Virtual input contamination did not affect real logits; inconsistent virtual indices were rejected.
- Finite gradients reached all four network components; virtual input gradients were zero.
- Synthetic masked loss: 2.8019003868103027.

The same integration script passed again after the constructor/configuration changes, with the same reported synthetic loss. No weight update was performed.

### 9.3 Immutable design and verified runtime loader

The Phase 06 design descriptor is retained byte-for-byte, including its historical status and configuration-usage fields. Its `implementation_status: not_started` and `automatic_runtime_configuration: false` describe the design snapshot, not the current runtime implementation status. Current implementation state is recorded in this report and the coordination documents rather than rewriting the pinned design artifact.

`src/shot_detection/models/configuration.py` adds a fixed-v1 runtime loader and a frozen `ModelConfiguration` data class. The main entrypoint is:

```python
from shot_detection.models.configuration import build_model_and_loss

model, criterion, config = build_model_and_loss(project_root)
```

The loader reads the design JSON from a caller-supplied project root using its fixed expected SHA-256 digest. It verifies all referenced component JSON files, the preprocessing descriptor and the architecture document before constructing the model. Path handling rejects absolute paths, parent traversal and resolved paths escaping the project root. Supported schema and architecture version, spatial/embedding/fusion/TCN dimensions, output-channel ordering, positive-weight values, convolution schedule, context partition and preprocessing/model geometry are checked. Actual constructed parameter count and receptive fields are compared with the descriptor. The loader supplies verified dimensions/dilations to the model constructor and the verified positive-weight values to the loss constructor.

The checksum policy intentionally rejects even a whitespace-only change to a pinned component. A future configuration change must be versioned and accompanied by supported implementation and renewed provenance. This mechanism validates the known v1 snapshot; it is not a general schema validator for arbitrary or newly rehashed model JSON. It also does not dynamically implement the postprocessing alternatives, all experiment flags, optimizer settings or a new spatial architecture. The original component specifications include design-time ablation candidates that remain inactive.

The configuration validation script `scripts/training/validate_model_configuration.py` reported the expected values:

| Field | Verified value |
| --- | --- |
| architecture_version | v1 |
| embedding_dimension | 128 |
| temporal_channels | 64 |
| dilations | 1, 2, 4, 8, 16 |
| positive_weights | 14.192492695818565, 7.5228427797931525 |
| spatial_height / spatial_width | 36 / 64 |
| window_size / left / core / right | 256 / 63 / 131 / 62 |
| feature_receptive_field / raw_frame_receptive_field | 125 / 126 |
| trainable_parameters | 183,474 |

The configured forward output had shape (1,8,2). The configuration-derived loss (4.109554480238378) agreed with the analytical reference (4.109554480238377), a floating-point difference of approximately 8.88e-16 at the reported precision. The script also validated relocation of the configuration root by copying the referenced files into a temporary directory, without modifying original repository artifacts.

| Negative control | Observed result |
| --- | --- |
| Add one newline to the temporary TCN component copy | Rejected: checksum mismatch |
| Remove the temporary TCN component copy | Rejected: file not found |
| Alter the architecture version in the temporary design descriptor | Rejected: checksum mismatch |

The final architecture inventory confirmed that every Phase 06 JSON and `docs/MODEL_ARCHITECTURE.md` retained its established digest. Runtime construction is therefore reproducibly linked to the design without introducing undocumented architecture variants. Stronger configuration-property tests, checkpoint provenance and dynamic training configuration belong to subsequent implementation/testing work.

## 10. Complete model CUDA validation (07.9)

### 10.1 Slurm execution and test protocol

The permanent entrypoints are `scripts/training/validate_model_gpu.py` and `slurm/training/validate_model_gpu.sbatch`. The latter requests one Tesla GPU in the `low-gn` partition, four CPUs per task, 8 GiB of host memory and a ten-minute time limit. It runs the environment's Python interpreter in the submitted project directory, sets host threading variables, records the GPU and driver via nvidia-smi and calls the script with an exclusive-create job-specific report path.

| Execution item | Observed value |
| --- | --- |
| Slurm job | 36586 |
| Compute node | gn01.e4.cluster |
| Start | 2026-12-21 16:45:14 CET |
| End | 2026-12-21 16:45:19 CET |
| GPU | Tesla V100-SXM2-32GB |
| Driver | 570.86.10 |
| NVIDIA-reported memory | 32,768 MiB |
| PyTorch-reported total memory | 32,494.125 MiB |
| PyTorch / compiled CUDA / cuDNN | 2.14.1+cu126 / 12.6 / 91002 |
| Compute capability | (7,0) |
| Verified actual model parameters | 183,474 |
| Verified raw-frame receptive field | 126 |
| Dataset use | Synthetic input only |
| Optimizer update | None |

The environment and complete model were successfully initialized on one visible CUDA device. PyTorch's manual seed was set to 42, four CPU threads were set in the test, and cuDNN benchmarking was disabled. The model was created by the verified runtime factory. This is a fixed-seed smoke test, not a demonstration of bitwise deterministic training across all runs, kernels and GPUs. The approximately five-second wall-clock interval from the wrapper log is not a synchronized inference benchmark: it includes startup, environment queries, multiple different test cases and report generation.

### 10.2 Full-sequence versus stitched-window numerical equivalence

The central correctness test compares the actual complete model (including spatial CNN, embedding differences, TCN and affine head) in evaluation mode on a synthetic complete sequence and on operational Phase 05 windows built from the same raw frames, with the same model weights. Inputs are RGB uint8 and use the exact decoder-index and input-mask convention. Each window is 256 positions; out-of-range positions are represented by index −1 and zero-filled pixels. The script collects only real core logits, using the existing `TemporalWindow` local and global core boundaries, then reconstructs the original sequence.

A counter must equal one at every real global position, detecting missing, duplicated or misaligned core contributions. The compared arrays are raw two-channel logits, not thresholded decisions. Both reference and stitched outputs are checked for finiteness. Numerical comparison uses the pre-established float32 tolerances, absolute 1e-5 and relative 1e-4. These thresholds were not increased after witnessing the results.

| Sequence length (frames) | Windows | Maximum absolute error | Result |
| ---: | ---: | ---: | --- |
| 1 | 1 | 2.682e-07 | PASS |
| 70 | 1 | 1.907e-06 | PASS |
| 131 | 1 | 0.000e+00 | PASS |
| 132 | 2 | 0.000e+00 | PASS |
| 256 | 2 | 0.000e+00 | PASS |
| 263 | 3 | 0.000e+00 | PASS |
| 400 | 4 | 1.550e-06 | PASS |
| 1024 | 8 | 1.431e-06 | PASS |

All eight synthetic lengths passed. The largest displayed absolute difference is 1.907e-06, approximately 19.1% of the absolute tolerance alone. The tests cover short inputs with padding, a complete core, the first extra position beyond a core, multiple windows, partial final cores and a longer eight-window sequence. Observed agreement supports the 63/131/62 partition and intermediate masking policy for the implemented model in the tested conditions.

The tested lengths sum to 2,277 complete-sequence frame positions and 22 operational windows. This is a small synthetic correctness campaign, not a dataset-wide model evaluation. The result does not mathematically prove numerical equivalence for all possible videos, parameters, precision modes or kernel implementations, and it does not prove that discretized decisions remain unchanged for probabilities very near a threshold. Structural receptive-field reasoning explains why the chosen halos suffice, while the actual tests verify important boundary cases. Real-video preprocessing integration, final checkpoint behavior and complete-video prediction reconstruction remain testing gates.

An additional isolation test used a padded synthetic video of length 70 and changed the values at every virtual input pixel from zero to 255. Real-frame logits remained equivalent under the same tolerance. This complements the CPU component tests that exercised virtual NaN inputs and gradients. The separate Phase 06 reduced-width negative control established that skipping intermediate masking can introduce boundary discrepancies; that negative-control architecture was not rerun as an actual complete CUDA model in this phase.

### 10.3 Complete CUDA backward pass

A 132-frame synthetic video supplied the first operational window of length 256, with 131 real core frames, the left halo and a partial right halo. The first global frame was excluded from supervision. The synthetic supervision included hard-arrival targets at global positions 10 and 57 and gradual-arrival targets at positions 76 through 95 inclusive. For both channels, the mask included only real, core, non-first-frame positions, yielding 130 supervised positions per channel, 260 channel-position elements in total. The uint8 fixture was converted to normalized float32 with input gradients enabled to test the complete backward graph, including virtual-position isolation.

| Observed quantity | Result |
| --- | --- |
| Input shape | (1,256,3,36,64) |
| Output shape | (1,256,2) |
| Supervised channel-position elements | 260 |
| Synthetic weighted masked loss | 1.299582839012146 |
| Spatial encoder gradients finite and nonzero present | PASS |
| Temporal fusion gradients finite and nonzero present | PASS |
| Temporal network gradients finite and nonzero present | PASS |
| Classification head gradients finite and nonzero present | PASS |
| Virtual input gradients exactly zero | PASS |
| Optimizer update performed | False |

For every trainable tensor examined, gradients existed and were finite; each component had at least one nonzero gradient. This is not a statement that every individual scalar gradient had to be nonzero. The loss is only a numerical sanity check under random initialization and synthetic labels. It is not a real-data performance metric.

### 10.4 Preliminary observed GPU memory

| Measurement | MiB |
| --- | ---: |
| Maximum PyTorch allocated memory | 407.37548828125 |
| Maximum PyTorch reserved memory | 518.0 |

The test reset peak memory statistics before the operational-window backward computation and synchronized CUDA before reading the counters. The reported values are allocator observations for this single synthetic batch and specific process/device state. Memory already allocated or reserved at reset can contribute to the observed baseline, and reserved memory includes allocator-managed capacity rather than only live tensor payloads. These counters do not measure all GPU memory external to the PyTorch allocator, and they are not a measured training-loop peak with Adam state, optimizer steps, mixed precision, data loading, checkpointing or multiple concurrent workers.

The initial analytical parameter payload was approximately 0.700 MiB in float32; the much larger observed allocator peak illustrates the cost of forward/backward activations and temporary computation. The observed 407.38 MiB allocation and 518 MiB reservation show that the tested single-window graph ran on the V100. They are not sufficient for choosing a final batch size by linear extrapolation, declaring a maximum usable batch size, or asserting comparative efficiency against a baseline. Batch-size/precision selection and end-to-end throughput must be measured independently in subsequent phases under documented conditions.

### 10.5 Evidence preservation

The job wrote the detailed JSON summary at `logs/model_gpu_validation_36586.json`. Its reported SHA-256 digest is:

```text
fdeccba7b32f41f9bfe2d28296832c8403c4385dbb4c7618cea41ecf775b7da8
```

As a compact permanent record, the author copied the evidence to `docs/evidence/phase07/model_gpu_validation_36586.json`, with the same digest verified at both the source and destination. The report records the environment, design digest, actual parameter count, tolerance, eight sequence-level results and backward/memory results, together with explicit synthetic-data-only, no-dataset-access and no-training-start flags. The JSON is intentionally included in the Phase 07 Git closure. Large or temporary runtime logs, environments, full datasets and checkpoints are not part of that commit.

## 11. Reproducible validation and preliminary closure (07.10)

### 11.1 Execution entrypoints

After the dedicated environment is created and the package installed in editable mode, component and configuration smoke checks can be run from the project root:

```bash
for script in \
    validate_spatial_encoder.py \
    validate_temporal_fusion.py \
    validate_temporal_tcn.py \
    validate_classification_loss.py \
    validate_model_integration.py \
    validate_model_configuration.py
do
    CUDA_VISIBLE_DEVICES="" \
        PYTHONDONTWRITEBYTECODE=1 \
        micromamba run -n sbd-torch python \
        "scripts/training/$script" || break
done
```

The existing acquisition and preprocessing regression suite remains separate:

```bash
PYTHONPATH="$PWD/src" \
    PYTHONDONTWRITEBYTECODE=1 \
    micromamba run -n sbd-ml python \
    -m unittest discover -s tests/unit -q
```

On the authorized HPC partition, inspect outstanding jobs first, avoid duplicate submissions and use the persistent wrappers:

```bash
mkdir -p logs
squeue -u "$USER"
sbatch slurm/training/validate_torch_gpu.sbatch
# After environment validation, when a new full-model check is needed:
sbatch slurm/training/validate_model_gpu.sbatch
```

Inspect job-specific outputs for actual completion and success. A successful submission is not a successful execution. These commands do not launch a full training run. The previously collected JSON evidence is a historical record: a later execution should produce a separately identified report, not overwrite the established evidence artifact.

### 11.2 Final preliminary validation evidence

| Check | Result |
| --- | --- |
| Starting checkpoint | ca3668d, Phase 06 closure |
| New architecture implementation smoke checks | PASS, each recorded script summary |
| Configuration-backed model construction and integrity controls | PASS |
| Actual TCN CPU full/chunked numerical equivalence | PASS, 4 sequence lengths |
| Complete V100 full/chunked numerical equivalence | PASS, 8 sequence lengths |
| Complete CUDA backward and virtual-gradient exclusion | PASS |
| GPU evidence source and repository copy | SHA-256 verified, identical |
| Earlier unit suite | PASS, 148/148 in 0.219 s |
| PyTorch environment pip check | No broken requirements found |
| Environment installer shell syntax | PASS |
| Both persistent GPU Slurm wrappers | Bash syntax PASS; observed jobs completed |
| Phase 06 model configuration and architecture-document digests | Unchanged |
| Prior phase report digests | Unchanged |
| Previous project checkpoint and status | Expected HEAD; ordinary status clean |

The final regression output contained the line `gzip: stdin: invalid compressed data--crc error`, consistent with the previously documented intentionally corrupted-gzip extraction fixture, followed by `Ran 148 tests in 0.219s` and `OK`. The 148 unit tests are the already existing 21 acquisition tests and 127 preprocessing tests. The new PyTorch checks run through eight persistent validation scripts (including the two GPU entrypoints); they are smoke/reference checks, not a newly counted unittest-discovery suite. It would be misleading to add lengths, gradient checks and script counts to the 148 unit tests and report a single inflated test count.

### 11.3 Preserved architecture and phase reports

The following digests were observed again at the end of Phase 07; they match the values recorded at Phase 06 closure.

| Artifact | SHA-256 |
| --- | --- |
| `configs/model/boundary_validation_v1.json` | `79b59c3cb2f8299c430004d295f522dfef9775f9fe8c5b35cc565f4aeb6e1c9b` |
| `configs/model/classification_loss_v1.json` | `57d9986f5312940a40817e92057cb1ddcaaebe865f38952ded65b51c4f79f891` |
| `configs/model/lightweight_sbd_v1.json` | `2a2b242daf74464cd65dda9d802049819a3fb0db713fb1a9ee7de672ce7790d0` |
| `configs/model/model_complexity_v1.json` | `07e331e9fd5d52dec556aa23cb552a1f7e81051d18784f02974a5cbcac7aef2d` |
| `configs/model/spatial_encoder_v1.json` | `94da5090a9687664f5a33d76109dab8bc239a861b38b8eaf577524fb3b328a41` |
| `configs/model/temporal_fusion_v1.json` | `4f2cdf9b37cc6d90f5ea70ad59ebc73e34ffad0355d69c970aa5a804db267399` |
| `configs/model/temporal_tcn_v1.json` | `5f8f4a28e6f782d5f5e1e1b804574403a3a90de173088a9e8e7a6d4b25c0ecc3` |
| `configs/model/transition_postprocessing_v1.json` | `eedbd7ffb61d023ef5ee9fbdeb7d3a7eec6b7cd3cb12125a5debaeb49db03800` |
| `docs/MODEL_ARCHITECTURE.md` | `052fd70927f73ee308c61e1798b61d84a6be04b11ea363849c541d41cf383046` |
| `docs/phases/00_cluster_resource_audit.md` | `d17616a0ac26bd87932c89fd681372d321d9525c6032337721d14207064b1857` |
| `docs/phases/01_repository_initialization.md` | `0cde641060fe28035f49d7cc39a46d8d9fb80801bd1372970c6ebcc891f7ca73` |
| `docs/phases/02_state_of_the_art.md` | `f3c9e7e5b853c337609fafb276b1259294f6d8899210fc5461b7b9107f2b4019` |
| `docs/phases/03_dataset_acquisition.md` | `0deb7ddf67dc26a2a9fb8288e13dd6f38cb53c55757cf1085007d751dc91aa48` |
| `docs/phases/04_dataset_analysis.md` | `5c6283371968b769326978a289daa46a3b8faf817c085e5e376190bfa9dd763d` |
| `docs/phases/05_data_preprocessing.md` | `c841275d1c772a7f2205032984e68b3bc864cfbc615ecfb8e9e89cd76b282adb` |
| `docs/phases/06_architecture_design.md` | `8f034ee2eab4ff244987fd33a39c640a742b2a42e472786c0cb38f2934bbd339` |

The separate previous repository at `$HOME/projects/shot-boundary-detection` again reported HEAD `94c8715ce34d022482e9e1f4ffc0dbf2e96dda90` and ordinary Git status `## master`. This preserves the reported Git checkpoint and tracked/untracked status, not an exhaustive audit of ignored files or physical video bytes.

### 11.4 New implementation and evidence artifact checksums

The observed preliminary closure hashes are recorded below. They pin the source, entrypoints and evidence inspected in this phase; not every newly added package initializer was individually hashed by the supplied checksum command.

| Artifact | SHA-256 |
| --- | --- |
| `src/shot_detection/models/classification_head.py` | `f763e218e11cc8a069fd774ea2873f23930739bb88d99f93e6cb2127abbdb414` |
| `src/shot_detection/models/configuration.py` | `cb5fcd2df371491a768963391a0b71ab7159c0ea52bd975765bb95a8003e1f98` |
| `src/shot_detection/models/__init__.py` | `493d73d13f74c1807e9e5dc862fef2af78ba2070ab4fc30d031d425b405daea0` |
| `src/shot_detection/models/lightweight_sbd.py` | `4e97ac4db573a073e9f99b7b4c372c86f5465cc38c9891f19f578f9cf2cd6556` |
| `src/shot_detection/models/spatial_encoder.py` | `cfdcc2843212111478fffd1b985e8930897d16c8962432f9620f185a13b2ecdb` |
| `src/shot_detection/models/temporal_fusion.py` | `c60649d23321d7f4c54bfc861a04de284b7be4eea654ecbb4dc32f1b13c97f43` |
| `src/shot_detection/models/temporal_tcn.py` | `c8a26ff25614cdfd9d87bf232c33fcb2367eebd3342b38eda939b8abbba636e3` |
| `src/shot_detection/training/losses.py` | `133289615e3d567f9ce6556632541278798929a3085fc971edad24c6d3df3a5b` |
| `scripts/training/validate_classification_loss.py` | `09ed76763a3d0a6a0650c54d646da60669ee70f8eba6291be9ac6ed4e8e5d77f` |
| `scripts/training/validate_model_configuration.py` | `34f44883b63320c0f3ef7339b2e2ff5fc6dd9c5805abeea6f823b6976b4263ed` |
| `scripts/training/validate_model_gpu.py` | `9021ee223e1e2b4eb63c9aea80bc75b55607ce336e2b7e000f907d2a3989fa3a` |
| `scripts/training/validate_model_integration.py` | `856933e201465e5e688c1c49ceae0ebc4076dec1a4da5214fa912f52fde2db1e` |
| `scripts/training/validate_spatial_encoder.py` | `bdf5504c10f13c854f11d69900f1f4942275d890e68bc87d890951d62ba9d5a2` |
| `scripts/training/validate_temporal_fusion.py` | `1a1bd4646a781a7b86f6b9c5502a390c5f0457bf2ac08d7b2a3ba526c9a0071f` |
| `scripts/training/validate_temporal_tcn.py` | `1cfc74c4cacdbe3b5937761b27359ba25b25d23937bf1a116344e79b7487e90b` |
| `scripts/training/validate_torch_gpu.py` | `27ddbde41b728ebc868e4ed958bdeeada59f5ebdaaae3c1c2669a0c349490214` |
| `slurm/training/validate_model_gpu.sbatch` | `b2d91c2434e10311bb7e40290f76221f5dc802e77e2f029b8dd784edc1447921` |
| `slurm/training/validate_torch_gpu.sbatch` | `20b84f19b00247ed1d727ec44ce40ef6908050b48b8c55e44e5e357ba1b99b20` |
| `pyproject.toml` | `25fd1ab832b7d53a29f777f2a5e57a6e6ed2bd64d8ed9f81608dc0c7a0f15d88` |
| `docs/evidence/phase07/model_gpu_validation_36586.json` | `fdeccba7b32f41f9bfe2d28296832c8403c4385dbb4c7618cea41ecf775b7da8` |
| `environments/create_sbd_torch.sh` | `35cb60a5efbbafbc2b39f4c02ccfa37ab4a72ababf4484e9a70d6ee07573bc80` |
| `environments/requirements-torch-cu126.txt` | `264a5286d4513c8aa2b7665e0eafd3ad4f099263fe3c25086e002059213b5e69` |
| `environments/sbd-torch-conda-explicit.txt` | `06ccaac25a0821bab49aac466f6cd302bd554abe797b1f5c52cc5cad715d7dfd` |
| `environments/sbd-torch-gpu-validation.json` | `276363bb73dc4fab77908443276365e0a05810555bdcafedc3f0d82150ff0f2d` |
| `environments/sbd-torch-pip-inventory.txt` | `52efa6100f7ada1a7214c58308e43e8007a7c3b361cbf90d86ed5788e1c13b3e` |
| `environments/sbd-torch.yml` | `81c61f902b4eadb798c6855f69bcc8042121c4664408b6eddeb931f1d50ba09b` |

### 11.5 Intended repository closure inventory

Before report import and coordination updates, the supplied Git status listed the following 32 new files only:

- `docs/evidence/phase07/model_gpu_validation_36586.json`
- `environments/create_sbd_torch.sh`
- `environments/requirements-torch-cu126.txt`
- `environments/sbd-torch-conda-explicit.txt`
- `environments/sbd-torch-gpu-validation.json`
- `environments/sbd-torch-pip-inventory.txt`
- `environments/sbd-torch.yml`
- `pyproject.toml`
- `scripts/training/validate_classification_loss.py`
- `scripts/training/validate_model_configuration.py`
- `scripts/training/validate_model_gpu.py`
- `scripts/training/validate_model_integration.py`
- `scripts/training/validate_spatial_encoder.py`
- `scripts/training/validate_temporal_fusion.py`
- `scripts/training/validate_temporal_tcn.py`
- `scripts/training/validate_torch_gpu.py`
- `slurm/training/validate_model_gpu.sbatch`
- `slurm/training/validate_torch_gpu.sbatch`
- `src/shot_detection/__init__.py`
- `src/shot_detection/data/__init__.py`
- `src/shot_detection/evaluation/__init__.py`
- `src/shot_detection/inference/__init__.py`
- `src/shot_detection/models/__init__.py`
- `src/shot_detection/models/classification_head.py`
- `src/shot_detection/models/configuration.py`
- `src/shot_detection/models/lightweight_sbd.py`
- `src/shot_detection/models/spatial_encoder.py`
- `src/shot_detection/models/temporal_fusion.py`
- `src/shot_detection/models/temporal_tcn.py`
- `src/shot_detection/training/__init__.py`
- `src/shot_detection/training/losses.py`
- `src/shot_detection/utils/__init__.py`

The report itself and the four coordination-document updates (README, roadmap, decision register and status) are the additional intended closure files. The phase commit should therefore include these 32 new implementation/evidence artifacts, this phase report and the four intended tracked-document changes, provided the actual final status matches this scope. Do not stage ignored environment directories, logs, Python caches, generated packaging metadata, physical data or other incidental files. Use selective staging rather than indiscriminate staging.

## 12. Implementation decisions and remaining reservations

### 12.1 Decisions to reconcile with the register

The existing decision register contains D001–D075 at the starting checkpoint. The following entries or refinements should be reconciled with the actual current register, using consecutive new identifiers when updating it.

1. Record the author's scoped authorization to conduct Phase 07 implementation and smoke testing while awaiting the instructor response, explicitly excluding complete training and not treating this as instructor approval.
2. Adopt the separately validated `sbd-torch` Python 3.10.22 / PyTorch 2.14.1+cu126 environment for the initial native Volta model implementation; preserve the preprocessing and previous project environments.
3. Adopt the reusable `src/shot_detection` package and componentized PyTorch implementation of the pinned v1 design. Record the actual 183,474 trainable parameter count and the two independent raw logit outputs.
4. Implement the weighted masked BCE objective using the effective main-training positive weights, pre-loss masking, active-channel reduction and no-loss result for all-masked batches. The training loop must implement the specified update-skipping behavior; supplemental loss integration remains optional and untested.
5. Introduce strict fixed-v1 runtime construction from the immutable, checksum-verified architecture snapshot and preprocessing descriptor. Version new configurations rather than silently accepting altered artifacts or unsupported architecture choices.
6. Retain the intermediate masking and 63/131/62 temporal partition, supported by the actual component and complete-model CUDA equivalence results. Require real-data and checkpoint-level integration checks before final inference and evaluation.
7. Preserve the environment inventories, GPU validation evidence and persistent Slurm wrappers. Treat the observed single-window CUDA memory result as an implementation smoke observation, not a basis for a final training batch size or comparative efficiency claim.

The existing design decisions D069–D075 remain applicable; factual statuses should be advanced where implementation has now been verified rather than duplicated or rewritten as unrelated design changes. The instructor prerequisite D044 and earlier scoped author exceptions remain historically accurate. The author has not authorized a complete training run through this Phase 07 scope, and no response from the instructor should be inferred.

### 12.2 Reservations and required follow-up gates

| Area | Phase 07 progress and remaining gate |
| --- | --- |
| Instructor response | Scoped author authorization for implementation/smoke tests recorded; instructor approval remains unconfirmed and substantive later work requires the applicable project decision. |
| Environment | Native V100 PyTorch operation verified on gn01. Other nodes/accelerator types, precision modes, clean rebuild and actual multimedia dependencies in the framework environment remain open. |
| Front-end CUDA warning | CPU checks passed despite stub-driver warning; GPU checks must run on allocated GPU nodes. |
| Data integration | Phase 05 verified preprocessing independently. No real ClipShots video or real collated batch has passed through the model in Phase 07. Verify the unified environment, role isolation, provenance and actual batch transfer next. |
| Spatial resolution and architecture | Implementation matches the initial design; 64 × 36, global pooling, embedding differences and capacity remain choices requiring development-only accuracy/efficiency evaluation. |
| Temporal boundary correctness | Actual CPU TCN and complete CUDA synthetic equivalence passed at fixed tolerances. Test real data, learned checkpoint weights, precision and stitching/postprocessing integration. |
| Input checking | Float32 inputs are assumed normalized; dtype/shape/mask/index consistency is checked. Full video identity, consecutive core mapping and physical data validity remain caller responsibilities. The value checks may synchronize CUDA and require profiling later. |
| Training objective | Actual masked BCE and synthetic gradients passed, including inactive/all-masked cases. Optimizer-step exclusion, batch-level reduction semantics, training stability, AMP and checkpoint resume remain untested. |
| Class imbalance | Initial sqrt(N/P) weighting implemented and loaded. The weight policy and optional stratified sampling are not experimentally selected. |
| Supplemental supervision | Positive-only pipeline and isolated unweighted loss reference are available. No joint training, coefficient selection or supplemental contribution has been tested. |
| Runtime configuration | Fixed known v1 snapshot verified at initialization, rather than a general architecture/configuration engine. Dataset-level integrity remains the data loader's responsibility; final training/inference settings and checkpoint provenance remain open. |
| Event decoding | Phase 06 reference checked synthetic interval geometry; the production full-video probability stitching and event decoder are not yet integrated with this neural model. Consecutive-cut collapse, conflicts, threshold calibration, matching and final metric rules remain to be tested. |
| Efficiency | Actual parameter counts and one synthetic CUDA forward/backward memory observation obtained. Final throughput, optimizer memory, batch size, scheduler, worker scheduling, repeated-epoch I/O, training time and end-to-end inference measurements remain unverified. |
| Evaluation | No final-test inference, accuracy, precision, recall or F1 produced. Common one-to-one matcher, comparison settings and freeze policy remain future work. |
| Dataset limitations | Zero-byte source identity, weak annotation negatives, annotation ambiguities, contradictory duplicate exclusions and unresolved visual/re-encoded duplicate leakage remain as documented. |
| Prior environmental limitations | Personal quota policy, separate TransNetV2/TensorFlow accelerator compatibility, and publication/license/remote decisions remain as applicable. |

The initial architecture was designed to be small, but a small parameter count alone does not establish a lightweight deployed system. The spatial encoder accounts for about 96% of the analytical convolution/linear MACs, while the temporal network accounts for roughly two thirds of the trainable parameters. Sequential decoding, transfer, normalization, redundant temporal context and runtime scheduling may dominate practical performance. These factors must be separated in later measurements, with model-only and end-to-end results reported independently.

## 13. Completion criteria and transition to model testing

The Phase 07 implementation objectives have been met at the level of an initial executable candidate: dedicated PyTorch environment, reusable package, spatial/fusion/TCN/head components, stable masked loss, verified runtime configuration, actual parameter count, CPU integration smoke checks, actual complete CUDA forward/backward, and synthetic temporal reconstruction correctness. The earlier 148-test regression passed without reported failures, the model design artifact hashes are unchanged, the previous repository's HEAD and ordinary status match the existing checkpoint, and compact GPU evidence has been prepared for version control.

The phase may be recorded as **COMPLETED WITH RESERVATIONS** once this report is imported and the coordination documents are reconciled and committed. Model state should be described as implemented and synthetically validated on CPU and CUDA, not trained, optimized, validated on ClipShots, or experimentally selected.

Phase 08 — Model Testing should focus on the additional correctness gates, subject to the applicable project authorization:

- Inspect the Phase 08 roadmap and current decision register before choosing exact test scope.
- Extend reproducible framework tests for input validation, masking, loss gradients, model construction, checkpoint and configuration behavior, including negative cases relevant to the final use.
- Establish a compatible model/data execution environment and perform controlled real-video development-only pipeline and batch integration checks before any assumption of ready training.
- Test the conversion from representative dataset output to CUDA tensors, label alignment, virtual/core handling, final partial batches, role isolation and reconstruction of predictions. Maintain the official test-set restrictions.
- Test explicit no-loss update-skipping behavior when the optimizer loop is implemented; separate synthetic or scoped pilot behavior from a primary training experiment.
- Plan measured resource and precision checks with allocated Slurm resources, avoiding unsupported extrapolation from the B=1 synthetic memory observation.
- Keep supplemental/synthetic supervision alternatives as controlled experiments; calibrate thresholds and select architecture/training settings only on permitted development data.
- Preserve the later training, model-selection, inference, evaluation and baseline-comparison phases as separate work. Do not prematurely record final performance claims.

### Closure procedure

Import the exact report into `docs/phases/07_model_implementation.md`, validate its digest and all prior phase report digests, verify the starting checkpoint and artifact hashes, and reconcile README, roadmap, status and decisions without changing the historical Phase 06 design configuration. Preserve the instructor prerequisite and distinguish the scoped Phase 07 author decision from approval. Stage only the intended new source, environment definitions, validation entrypoints, compact JSON evidence and documentation. Verify the staged diff and record the resulting commit and clean working-tree status. No final Phase 07 Git commit identifier is claimed here because repository closure had not been performed when this report was prepared.

---

**Evidence basis:** Prior Phase 04/05 data and preprocessing contracts and Phase 06 architecture design, together with the author's supplied cluster outputs dated 2026-12-21: PyTorch installation/import and environment inventory, Slurm CUDA job 36560, editable package installation, component parameter/shape/gradient tests, actual CPU TCN boundary validation, weighted-loss validation, complete CPU integration, configuration-loader negative controls and repeated integration, Slurm CUDA job 36586 and its checksum-verified evidence copy, 148-unit-test regression and final repository/artifact inventory. Cluster execution and output collection were performed by the author. This report is a synthesis of the supplied evidence; it does not claim independent access to, or independent execution on, the cluster by the report writer.
