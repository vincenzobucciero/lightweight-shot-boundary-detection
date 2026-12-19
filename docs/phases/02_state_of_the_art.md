# Phase 02 — State of the Art

**Project:** Lightweight Shot Boundary Detection  
**Author:** Vincenzo Bucciero — Università degli Studi di Napoli Parthenope  
**Date:** 2026-12-19  
**Repository:** `lightweight-shot-boundary-detection`  
**Starting checkpoint:** `a79670cc75dc7c147a645cde11bf28aaf2ad203d` (Phase 01, branch `main`)  
**Scope:** literature review, methodological synthesis, preliminary architecture study and experimental requirements  
**Status:** study consolidated; repository import, verification and Phase 02 closure pending

## 1. Objective and scope

The previous shot boundary detection (SBD) project compared two available detectors without implementing a new learning-based detector. The new project addresses this limitation by developing, training and evaluating an original implementation of a compact spatiotemporal neural network for offline video shot boundary detection. The main scientific question is whether a deliberately lightweight spatial encoder combined with an explicit temporal model can achieve a useful accuracy–efficiency trade-off on real video transitions.

The comparison will include:

- **PySceneDetect ContentDetector:** a classical, interpretable appearance-difference baseline.
- **TransNet V2:** a pretrained, established deep SBD baseline.
- **Our detector:** a new implementation, with trainable spatial and temporal components, developed and trained within this repository.

The project is not simply a combination of existing detectors; neither baseline will serve as an inference component of our model. Inspiration from existing architectural principles is explicitly acknowledged. Original implementation does not, by itself, establish research novelty, superiority or state-of-the-art performance.

This phase studies seven selected papers, connects the project to the multimedia course, identifies data and evaluation constraints, and proposes a testable architecture and protocol. It does not implement a model, install dependencies, launch training, download the dataset, modify the previous repository or claim experimental results for the new model. The proposed architecture is not yet a locked implementation specification. Substantive implementation and long-running experiments remain subject to the project approval and subsequent phase gates.

## 2. Research questions and review method

The review addresses four related questions:

1. What visual and temporal evidence distinguishes a shot boundary from motion inside a shot?
2. Which published SBD architectures and training strategies provide relevant design lessons?
3. Can a factorized 2D spatial encoder and 1D temporal model reduce computation while retaining useful temporal context?
4. Which evaluation practices are required to compare a custom model against existing baselines without test leakage?

Seven papers were selected for direct relevance rather than by a systematic exhaustive literature survey. Five concern SBD directly; two provide architectural foundations for efficient spatial feature extraction and temporal sequence modeling. The supplied arXiv versions are the primary references used here. Reported figures are attributed to the respective studies and must not be interpreted as measurements from this repository. Where the source uses a different evaluation protocol, dataset version, hardware or timing scope, no numerical speedup or ranking is inferred for our project.

### 2.1 Reviewed papers

| ID | Reference | Purpose |
| --- | --- | --- |
| R01 | Souček and Lokoč, TransNet V2 (2020) | Strong pretrained baseline, temporal modeling, similarity features and synthetic transitions |
| R02 | Souček, Moravec and Lokoč, TransNet (2019) | Dilated temporal context and frame-level predictions |
| R03 | Bai, Kolter and Koltun, TCN (2018) | Residual dilated temporal convolution and receptive field analysis |
| R04 | Sandler et al., MobileNetV2 (2018; supplied revision 2019) | Efficient spatial encoding through depthwise separable and inverted residual blocks |
| R05 | Gygli, Fully Convolutional SBD (2017) | Lightweight, temporally convolutional end-to-end SBD |
| R11 | Tang et al., Deep Structured Models / ClipShots (2018) | Dataset, difficult transitions, class-specific detection and temporal localization |
| R12 | Hassanien et al., DeepSBD (2017) | 3D CNN classification, synthetic supervision and hard negatives |

The identifiers follow the reference identifiers used during the study; they are not chronological numbering. Full references and identifiers for the supplied manuscripts appear in Section 12.

## 3. Connection to the multimedia course

The relevant course material is Lecture 4 (from PDF page 54 to the end) and Lecture 5 (PDF pages 1–22). It establishes the conceptual basis for the project: video representation, temporal segmentation, shot transitions, visual discontinuity and keyframe-oriented video analysis.

A video consists of temporally ordered frames. Shots are coherent sequences created by continuous acquisition or editing; shot boundaries are points or intervals separating shots. A semantic scene may contain several shots. Consequently, shot boundary detection must not be confused with semantic scene segmentation or object and action recognition.

A generic classical detector measures a dissimilarity score between frames:

```text
z(k, k + L) = D(phi(I_k), phi(I_(k+L)))
declare candidate transition if z(k, k + L) > T
```

Here, phi is a visual representation, D a dissimilarity, L a temporal separation and T a decision threshold. Pixel-level, block-level and histogram-based comparisons instantiate the same general idea with different robustness and information loss. Local changes may create false alarms, while gradual editing can distribute a transition over many frames and prevent any individual comparison from exceeding a threshold. Feature clustering and temporal analysis offer additional ways to structure video; keyframe selection is a possible downstream use, not an additional task of this project.

A hard cut produces a sudden discontinuity between adjacent shots. Dissolves, fades, wipes and other gradual transitions occupy a nonzero temporal span. Motion, camera shake, exposure changes, occlusion and flashes can resemble editorial changes but are not necessarily shot boundaries. Conversely, cuts between visually similar viewpoints can be difficult for simple appearance-based detectors.

The proposed model retains the course's central concept of comparing visual evidence over time, but learns the spatial representation and temporal decision function from annotated examples. It is intended for offline detection, where both past and future frames of the same video can be used. The output will be a list of transition events and, where supported, their types and temporal extent.

## 4. Study of direct SBD literature

### 4.1 R05 — Gygli: fully convolutional shot detection

Gygli proposes a small 3D fully convolutional network that predicts shot boundaries directly from resized RGB video. A fixed temporal receptive field is used to classify a target position; because the architecture is convolutional in time, larger sequences can be evaluated without repeatedly applying a separate classifier to heavily overlapping short windows.

The paper's architecture table uses a 64 × 64 spatial input with a minimum of 10 frames. With the dimensions written as width × height × time × channels, its example is:

| Operation | Kernel (space × time) | Output dimensions for 10 input frames |
| --- | --- | --- |
| Input | — | 64 × 64 × 10 × 3 |
| Conv 1 | 5 × 5 × 3 | 30 × 30 × 8 × 16 |
| Conv 2 | 3 × 3 × 3 | 12 × 12 × 6 × 24 |
| Conv 3 | 3 × 3 × 3 | 6 × 6 × 4 × 32 |
| Conv 4 | 6 × 6 × 1 | 1 × 1 × 4 × 12 |
| Final convolution / classifier | 1 × 1 × 4 | 1 × 1 × 1 × 2 |

The author reports 48,698 trainable parameters. For an input containing T frames (T ≥ 10), the network yields T − 9 temporal predictions under the paper's valid-convolution construction. Processing longer sequences with the necessary nine-frame overlap avoids evaluating every ten-frame window independently.

Training exploits the artificial nature of editing transitions. The paper generates approximately one million training frames from 79 source videos (about 3.5 hours), including abrupt cuts, cropped cuts, fades, dissolves and wipes. Dissolve/fade examples span several frames, and flash-like sequences provide negative examples. Binary classification is optimized using cross-entropy and SGD.

On RAI, the paper reports average F1 of 0.88 and processing speed of approximately 121 times real time on an NVIDIA K80 GPU; the pre-resized input benchmark reaches 235 times real time. These figures have different timing scopes from our future end-to-end evaluation. Tang et al. later report substantially poorer FCN performance on ClipShots under their evaluation [R11], demonstrating that accuracy on RAI is not sufficient evidence of robustness to difficult online videos.

**Design implications.** Predict densely in time; exploit overlapping computation; consider reduced input resolution; include difficult negative examples; measure real-video generalization. A small fixed temporal context may provide insufficient evidence for longer or visually ambiguous transitions, but the literature does not isolate parameter count as the cause of the FCN's lower ClipShots result.

**Evidence:** R05, architecture and generated-transition tables; RAI results and discussion.

### 4.2 R12 — Hassanien et al.: DeepSBD

DeepSBD formulates the problem as three-class recognition of fixed-length video segments: abrupt transition, gradual transition or no transition. Its C3D-derived architecture processes 16 RGB frames at 112 × 112 spatial resolution and uses a sequence of 3D convolutional layers followed by dense layers. The paper uses an SVM on the network's final classification features, merges segment predictions and applies histogram-based temporal post-processing to reduce specific false detections. Inference uses overlapping segments rather than a single dense sliding convolutional stream.

The training strategy makes synthetic annotations practical at scale. The authors report 220,339 synthetic 16-frame segments and 4,427 additional difficult negative segments acquired through bootstrapping (more than 3.5 million synthetic frame presentations plus approximately 70,000 hard-negative frames). The negative mining stage is particularly relevant: false detections by an initial model identify challenging within-shot changes for further training. The paper describes a balanced classification training setup, SGD-style optimization with momentum, dropout and a gradually reduced learning rate.

Reported results include approximately 0.94 F1 on RAI and approximately 19.3 times real-time processing in the reported speed experiment. The paper reports strong abrupt and gradual performance on TRECVID collections, but training availability and evaluation conventions differ across experiments. R11 later reports DeepSBD cut/gradual F1 of 0.815/0.528 on ClipShots in its own comparison. None of these numbers is a measurement on our local test split.

**Design implications.** A detector should represent motion and appearance across more than a frame pair. Real difficult negatives and class-aware training matter. We will initially avoid a heavy C3D stack, dense segment classifier, separate SVM and complex histogram-specific post-processing. Instead, use a shared lightweight spatial representation and learn temporal decisions directly.

**Evidence:** R12, network architecture, synthetic dataset, bootstrapping, evaluation and computational efficiency sections.

### 4.3 R11 — Tang et al.: Deep Structured Models and ClipShots

Tang et al. argue that hard cuts and gradual transitions encode different types of evidence. A hard cut is often a sudden semantic or appearance discontinuity. A gradual transition may have strong adjacent-frame similarity, yet contain characteristic temporal editing patterns.

The proposed detector first filters candidate transitions with a lightweight pretrained SqueezeNet feature extractor and cosine-similarity comparisons across multiple temporal scales (1, 2, 4, 8, 16 and 32 frames). Dedicated second-stage models then distinguish:

- **Hard cuts:** classification with a ResNet-50 model receiving concatenated image frames. In the paper's comparison, concatenation of six frames outperforms the tested two- and four-frame alternatives (reported F1 0.848 versus 0.782 and 0.816 respectively).
- **Gradual transitions:** temporal segment localization with a 3D ResNet-18-based network pretrained on Kinetics. Convolutional features support classification and regression of temporal intervals around default segments. In training, default segments with IoU above 0.5 or below 0.1 are assigned positive or negative labels respectively; temporal regression and classification losses are combined. Overlapping inference segments and non-maximum suppression produce localization outputs.

The paper introduces ClipShots as an online-video dataset intentionally containing difficult motion, camera shake, occlusion and other visually challenging cases.

| Original paper split | Videos | Hard cuts | Gradual transitions |
| --- | ---: | ---: | ---: |
| Training | 3,539 | 122,760 | 35,698 |
| Test | 500 | 5,876 | 2,422 |
| Total | 4,039 | 128,636 | 38,120 |

The local annotation release observed during Phase 00 differs from the original publication; see Section 7. The local manifest, not the paper's aggregate counts, will define the experiments.

The paper reports the following ClipShots results (F1, expressed on a 0–1 scale; source: its Table 4):

| Model | Cut F1 | Gradual F1 |
| --- | ---: | ---: |
| Fully convolutional SBD (Gygli) | 0.151 | 0.093 |
| DeepSBD (original) | 0.815 | 0.528 |
| ResNet-18 baseline | 0.831 | 0.688 |
| Full Deep Structured Models | 0.848 | 0.870 |

The paper's staged variants show that targeted methods can improve gradual transition detection. Reported speed figures use a TITAN Xp and the paper's own inference implementations; they are not interchangeable with later benchmark timings.

The paper discusses an event-matching convention related to TRECVID, including temporal intersection for transition detection and separate analysis of temporal IoU. The project will define and test its own explicit assignment rules rather than assuming that a repository script implements every convention in the paper.

**Design implications.** Preserve class-specific information when supervision supports it; use both local appearance changes and broader temporal context; evaluate on full ClipShots; audit dataset versions and temporal annotations; avoid adopting a multi-model cascade unless a later experiment justifies the added complexity.

**Evidence:** R11, filtering module, cut detector, gradual detector, dataset description, Tables 1–4.

### 4.4 R02 — Souček et al.: original TransNet

The original TransNet introduces Dilated DCNN (DDCNN) cells. Each cell contains four parallel 3D convolutions with kernel 3 × 3 × 3 and temporal dilation rates 1, 2, 4 and 8. Branch outputs are concatenated along the channel dimension. Multiple cells form spatially downsampled blocks, retaining the temporal dimension.

The selected model in the paper uses three stacked blocks with two DDCNN cells apiece, initial filter setting F = 16 and dense setting D = 256. Six cells provide a theoretical maximum convolutional temporal receptive field of 97 frames: starting from one frame, each cell adds up to 2 × 8 frames along its widest branch. A sequence of 100 resized RGB frames (48 × 27) is processed to yield frame-level boundary probabilities. This allows temporal context without the expense of very large dense 3D kernels.

Training uses artificially generated transitions from TRECVID IACC.3. The paper describes about 3,000 source videos and 54,884 extracted shot segments, 100 held-out manually annotated validation videos containing roughly 3,800 shots, and synthetic abrupt cuts and dissolves spanning 5–30 frames. Its training sequences have length 100, and it reports Adam optimization with a batch size of 20 over 30 epochs with 300 batches each.

During video inference, windows shift by 50 frames and only central predictions are retained, avoiding the outermost boundary predictions of each window. This does not imply that every retained position has the entire theoretical 97-frame receptive field filled by real input frames. Thresholding and grouping derive boundaries; the paper uses a threshold of 0.1 in its setup.

RAI results: the paper reports average per-video F1 around 0.94, and its reported aggregate event counts of 909 TP, 34 FP and 76 FN correspond to micro F1 of approximately 0.943. It reports 50 seconds of inference for approximately 98 minutes of preprocessed footage on a V100; this excludes parts of a complete video-processing pipeline and cannot serve as our runtime target.

**Design implications.** Dilations provide large finite temporal context; keep the temporal grid intact; support efficient dense temporal predictions and correct chunk handling. We do not need to reproduce the DDCNN architecture: a 1D TCN on compact 2D features is a separate, testable factorization.

**Evidence:** R02, Figure 1, model architecture, training and RAI evaluation.

### 4.5 R01 — Souček and Lokoč: TransNet V2

TransNet V2 extends the original DDCNN idea with improved convolutional cells, residual connections, normalization, spatial pooling and two complementary frame-similarity paths. Its published architecture is central to this project's choice of pretrained deep baseline.

The primary convolutional path takes RGB sequences of small 48 × 27 frames. Six DDCNN cells are arranged in three blocks, each using several temporal dilation rates. The paper describes factorization of 3D convolution into spatial and temporal operations, with 1 × 3 × 3 and 3 × 1 × 1 kernels, normalization and residual connections. The convolutional backbone retains the approximately 97-frame maximum temporal receptive field of the original design. The similarity pathways introduce additional dependencies; 97 frames must not be described as the complete model's exact end-to-end receptive field.

The learned feature similarity path pools spatial activations from the three blocks and projects concatenated features to a lower-dimensional space. It computes cosine similarities for a neighborhood of frames around each position. The second path computes similarities between RGB histograms (8 bins per color channel, 512 joint bins). Both similarity representations are fused with convolutional features and passed to a dense classifier. Thus, the model learns transitions while retaining explicit visual comparison information.

The network has two outputs with **different target semantics**, not one head per transition type:

1. A primary prediction is trained to mark one middle frame per transition, irrespective of duration or hard/gradual type.
2. An auxiliary output learns to mark all frames belonging to transitions, helping the optimization.

The second head serves as a training signal in the described standard inference setup. The publicly available model's usual inference flow uses the primary boundary probability, commonly with threshold 0.5. Exact pinned software behavior, frame conventions and weight provenance must be verified before running the baseline.

The paper uses synthetic cuts and dissolves as well as a fraction of actual ClipShots transitions. It reports coherent image transformations for temporal sequences, SGD with momentum, a positive-class weight for the main loss, lower weighting for the auxiliary loss and regularization. The published 50-epoch, 750-batch-per-epoch, batch-size-16 schedule corresponds to 600,000 sampled sequences, not 600,000 distinct videos or unique sequences. Approximately 17 hours including validation are reported for a V100 training setup.

The following training-composition results come from R01 Table 1 (F1 in percent, mean ± standard deviation; three selected best epochs from three independent runs as described in the paper; epoch selection based on validation performance):

| Training transition mixture | ClipShots | BBC | RAI |
| --- | ---: | ---: | ---: |
| 100% real | 66.4 ± 1.3 | 96.3 ± 0.5 | 86.4 ± 1.2 |
| 50% real, 50% cuts | 68.2 ± 0.7 | 96.6 ± 0.7 | 84.4 ± 0.6 |
| 50% real, 50% dissolves | 75.3 ± 0.8 | 96.3 ± 0.5 | 90.7 ± 0.7 |
| 15% real, 35% cuts, 50% dissolves | 77.0 ± 0.8 | 96.5 ± 0.5 | 91.2 ± 1.1 |
| 50% cuts, 50% dissolves | 77.5 ± 0.3 | 95.1 ± 0.5 | 93.2 ± 0.9 |

The effect is dataset-dependent. The results motivate evaluating synthetic training data, particularly dissolves, but do not establish that the same mix is optimal for our model, our local release or any independent validation set. We will establish a real-data baseline before optional controlled synthetic augmentation.

R01 Table 2 reports a re-evaluation on three benchmarks under the authors' common evaluation script:

| Detector | ClipShots F1 (%) | BBC F1 (%) | RAI F1 (%) |
| --- | ---: | ---: | ---: |
| TransNet | 73.5 | 92.9 | 94.3 |
| Hassanien et al. | 75.9 | 92.6 | 93.9 |
| Tang et al. (ResNet baseline) | 76.1 | 89.3 | 92.8 |
| TransNet V2 | 77.9 | 96.2 | 93.9 |

The comparison includes limitations explicitly noted by the authors: reconstructed or incomplete implementations and test-set threshold adjustments for some alternative models. The authors also discuss annotation imperfections and an additional proximity allowance of two frames in their evaluation. Consequently, 77.9% is a literature reference, not a local success criterion, and these numbers cannot be merged with R11's type-specific results.

**Design implications.** Use explicit temporal context, preserve appearance change features, avoid naïve frame-by-frame independent decisions, evaluate real and optional synthetic supervision separately, and include a strong baseline. The new detector will not reproduce TransNet V2's DDCNN stack or use it as a teacher in the primary experiment. Pretrained weights are for the reference baseline only.

**Evidence:** R01, Figure 1, Sections 2.1–2.3, Tables 1–2.

## 5. Study of architectural foundations

### 5.1 R04 — MobileNetV2: efficient spatial features

MobileNetV2 introduces inverted residual blocks with linear bottlenecks for efficient visual feature extraction. It exploits depthwise separable convolution, expanding a low-dimensional input into a wider representation, performing a depthwise spatial convolution and projecting linearly onto compact output features. A residual connection is possible when stride and channel dimensions permit it.

For a standard K × K convolution with Cin input and Cout output channels (ignoring bias), the weight count is:

```text
P_standard = K² × Cin × Cout
P_depthwise_separable = K² × Cin + Cin × Cout
ratio = 1/Cout + 1/K²
```

For K = 3, Cin = 32 and Cout = 64:

| Layer | Weights | MACs at 32 × 18 output resolution |
| --- | ---: | ---: |
| Standard 3 × 3 | 18,432 | 10,616,832 |
| Depthwise 3 × 3 + pointwise 1 × 1 | 2,336 | 1,345,536 |

The ratio is approximately 0.127, or roughly 7.9 times fewer weights and MACs for this particular comparison. This calculation assumes equal spatial output sizes, one depthwise kernel per input channel, no bias/normalization and the same output positions. It is not a measured runtime speedup. Memory traffic, kernel fusion, hardware utilization and implementation can substantially alter practical speed.

The inverted residual block has a pointwise expansion to t × Cin channels, a depthwise convolution and a linear projection to Cout. A small expansion factor can be considered for our lower-resolution video application; it need not reproduce MobileNetV2's usual expansion setting. Global pooling compacts representations and lowers temporal-model cost, but may lose spatial layout important for partial wipes or local edits. A small pooled spatial grid is a possible later ablation.

MobileNetV2 reports, among other configurations, approximately 3.4 million parameters and 300 million multiply-adds for its standard classifier, with 72.0% ImageNet top-1 accuracy. These classification results and device-specific latency measurements support the efficiency principle but do not constitute evidence of SBD accuracy.

**Design implication.** Implement a small, task-specific spatial encoder inspired by depthwise separable/inverted residual blocks, not a full ImageNet classifier. Benchmark it against a simpler conventional spatial encoder before adding architectural complexity.

**Evidence:** R04, Sections 3–4, architecture/efficiency tables.

### 5.2 R03 — Bai et al.: temporal convolutional networks

Bai et al. study generic Temporal Convolutional Networks (TCNs) for sequence modeling and compare them with recurrent networks. Their TCN combines causal convolutions, dilation and residual connections. Each residual block contains two dilated convolutional layers with the same dilation, nonlinearities, dropout and weight normalization. A 1 × 1 projection can align the residual channels.

For stride-one convolutions, each layer with kernel width k and dilation d increases the receptive field by (k − 1)d. With two such layers in each of L blocks and dilation d_i = 2^i for i = 0,...,L−1:

```text
RF = 1 + 2(k − 1) × sum(2^i, i=0..L−1)
   = 1 + 2(k − 1) × (2^L − 1)
```

For k = 3:

| Residual blocks | Dilations | Receptive field (frames / feature positions) |
| ---: | --- | ---: |
| 3 | 1, 2, 4 | 29 |
| 4 | 1, 2, 4, 8 | 61 |
| 5 | 1, 2, 4, 8, 16 | 125 |
| 6 | 1, 2, 4, 8, 16, 32 | 253 |

The growing receptive field requires relatively modest additional parameters at fixed channels and kernel size. For SBD, offline processing makes **noncausal** (symmetric) temporal convolution appropriate; the model can consider frames on either side of a transition within the same video. This changes the alignment and padding of the paper's originally causal formulation, but not the receptive-field span for the same layer configuration. It does not permit any use of future videos, test labels or evaluation statistics for training.

The paper's experiments concern general sequence tasks, not ClipShots. Its results support exploring convolutional sequence modeling; they do not prove that a TCN is superior to a recurrent model or a 3D CNN for SBD.

**Design implication.** Use a compact residual 1D TCN with exponential dilations as our candidate temporal module. Verify receptive fields, padding, temporal alignment and full-versus-chunked prediction equivalence with tests.

**Evidence:** R03, Section 3, architecture figures and empirical study.

## 6. Comparative synthesis and preliminary design

### 6.1 What the literature suggests

| Approach | Spatial representation | Temporal representation | Output / decision strategy | Main lesson for our implementation |
| --- | --- | --- | --- | --- |
| PySceneDetect ContentDetector | Handcrafted frame content differences, primarily HSV components | Consecutive-frame comparison | Threshold plus minimum-scene handling | Simple transparent reference |
| Gygli FCN | Small RGB 3D CNN | Short fully convolutional context | Dense boundary scores | Efficient overlapping computation |
| DeepSBD | C3D-style features | 16-frame segments | Three-class classifier, SVM and post-processing | Synthetic transitions and difficult negatives |
| Deep Structured Models | SqueezeNet + specialized ResNets | Multi-scale candidates and temporal intervals | Separate cut/gradual localization | Class-specific evidence, challenging real data |
| TransNet | Small RGB 3D DDCNN | Dilated parallel convolution | Dense binary boundary scores | Larger receptive field |
| TransNet V2 | Factorized 3D CNN + similarity paths | Dilated temporal and neighboring frame similarities | Primary and auxiliary supervision | Context + learned visual comparisons |
| Proposed candidate | Lightweight shared 2D encoder | Noncausal 1D residual TCN | Dense predictions and event decoding | Test accuracy–efficiency balance |

PySceneDetect is a software reference, not one of the seven reviewed research manuscripts. The previous project's ContentDetector and pretrained TransNet V2 integrations provide historical implementation experience, but their configurations must be pinned and revalidated for this project.

The common patterns in the successful research methods are temporal context, informative visual representations, the importance of supervision/negative sampling, efficient sequence inference and evaluation on real videos. The proposed method isolates these principles using a shared spatial encoder and a compact temporal network. No claimed innovation requires adding every mechanism from prior work.

### 6.2 Candidate model: frame encoder + explicit change feature + TCN

The following is a **preliminary candidate**, not final architecture or implemented code. Input size, channels, number of blocks and loss are subject to validation and resource checks.

```text
Video frames [B, T, 3, 36, 64]
        |
Shared compact 2D CNN (same weights for all frames)
        |
Embedding e_t [B, T, 128]
        |
Concatenate [e_t, abs(e_t − e_(t−1))]
        |
Channel projection [B, T, 64]
        |
Five residual noncausal TCN blocks
(dilations 1, 2, 4, 8, 16; two k=3 convs per block)
        |
Dense per-frame transition prediction
        |
Validation-calibrated decoding
        |
Timestamped boundary / transition intervals and optional type
```

The explicit difference feature is motivated by classical inter-frame comparisons. It is derived from learned embeddings, not hand-crafted threshold detections or baseline outputs. The spatial encoder is applied once per frame (or once per cached feature, depending on implementation). The TCN interprets sequences of features instead of applying 3D kernels to every spatial location. The approach may lose fine spatiotemporal patterns captured by a 3D CNN; this is a trade-off to measure rather than assume away.

Define e_0's difference channel consistently (for example, zeros at the true first frame of a video). Never subtract embeddings across different videos or independently reset differences at internal chunk boundaries.

### 6.3 Illustrative spatial encoder specification

Input H × W = 36 × 64 RGB; example downsampling stages:

| Stage | Channels in → out | Stride | Expansion | Spatial output H × W | Convolution / linear weights |
| --- | --- | ---: | ---: | --- | ---: |
| Stem 3 × 3 | 3 → 16 | 2 | — | 18 × 32 | 432 |
| Inverted residual 1 | 16 → 16 | 1 | 2 | 18 × 32 | 1,312 |
| Inverted residual 2 | 16 → 32 | 2 | 2 | 9 × 16 | 1,824 |
| Inverted residual 3 | 32 → 32 | 1 | 2 | 9 × 16 | 4,672 |
| Inverted residual 4 | 32 → 64 | 2 | 2 | 5 × 8 | 6,720 |
| Inverted residual 5 | 64 → 64 | 1 | 2 | 5 × 8 | 17,536 |
| Global adaptive average pooling | 64 → 64 | — | — | 1 × 1 | 0 |
| Linear embedding | 64 → 128 | — | — | — | 8,192 |
| **Spatial subtotal** | | | | | **40,688** |

The table assumes padding that preserves stride-one spatial sizes and rounds up for stride two (padding 1 for 3 × 3 convolution), explicitly expanded inverted residual blocks, an ungrouped 1 × 1 expansion/project and a depthwise 3 × 3 convolution without bias. For expansion factor t, the weight formula is t × Cin × (Cin + 9 + Cout). Residual additions are enabled only when stride and channels match. Normalization and activation choices must be specified during model design; these numerical estimates omit biases and normalization parameters.

With a 256 → 64 fusion projection, five constant-width TCN blocks and an illustrative three-logit head:

| Component | Calculation | Weights |
| --- | --- | ---: |
| Spatial encoder | Sum above | 40,688 |
| Fusion projection | 256 × 64 | 16,384 |
| TCN | 5 × 2 × 3 × 64 × 64 | 122,880 |
| Classification head | 64 × 3 | 192 |
| **Illustrative total** | | **180,144** |

This is an analytical count of convolutional and linear kernel weights only, not an exact PyTorch trainable-parameter count, operation count, GPU memory allocation or latency estimate. The implemented model must provide measured parameter counts; a changed output head, skip projection, normalization or feature grid changes the total. The order of magnitude (about 0.18 million kernel weights) motivates the lightweight hypothesis. A hard 200,000-parameter cap is not imposed; accuracy and measured efficiency will guide the decision.

### 6.4 Temporal receptive field, sequence construction and inference

For a five-block TCN with two kernel-3 convolutions per block and dilation 1, 2, 4, 8, 16, the temporal receptive field spans 125 feature positions, or 62 positions on each side under symmetric padding.

If the explicit difference feature is calculated from e_t and e_(t−1), the raw-frame dependency of an interior output extends one extra position to the left: **63 previous frames, the current frame and 62 following frames (126 raw frames)**. The distinction matters for chunked inference.

For an isolated sequence of 256 frames, retaining only positions with complete interior context yields:

- 132 valid positions if the 256 positions are already constructed feature vectors, since 256 − 62 − 62 = 132;
- 131 interior positions if differences must be constructed from the same raw clip, since 256 − 63 − 62 = 131.

At the true start and end of an entire video, use a documented padding policy rather than dropping conditions by accident. At internal chunk borders, retain sufficient halo context and stitch outputs so every global position is predicted exactly once. Alternatively, precompute embeddings and differences for a complete video, then apply TCN windows with feature-level halos.

A deterministic equivalence test must compare dense full-video inference with chunked inference over valid aligned positions. Dropout must be disabled and normalization behavior must not depend on the composition of inference chunks (for example, fixed evaluation statistics or local per-position normalization). Weight normalization is a weight reparameterization, not activation normalization, and should not be confused with batch or layer normalization. Compare within a justified floating-point tolerance.

The 256-frame window is an initial candidate. The selected receptive field and training length will be calibrated on development data and available GPU resources. No use of the final test set to choose the context length is allowed.

### 6.5 Target representation and loss options

The expected target classes are no boundary, hard cut and gradual transition. A mutually exclusive three-class logit head with weighted cross-entropy is a simple choice if the validated labels define unambiguous classes. Another option is separate hard/gradual logits with independent masked binary cross-entropy, which can explicitly represent unknown supervision for one event type. Neither choice is fixed by this phase.

Requirements for either implementation:

- Establish the annotation coordinate convention, incl./excl. interval endpoints, alignment of a hard cut with adjacent frames, frame-index origin and timestamps.
- Distinguish frame targets used for training from event targets used for evaluation.
- Respect unknown labels, invalid intervals and masks; an unannotated type is not automatically a confirmed negative.
- Handle all-masked batches safely (no NaN losses or accidental optimization on unknown targets).
- Define weights, sampling and thresholds using training/validation data only; avoid double-compensating class imbalance without checking effects.
- Decode probabilities into consistent intervals and optional transition labels; tune grouping, thresholds and gap-merging only on validation.
- Do not silently use synthetic validation or test clips in training.

A binary transition-only starting model is acceptable as an intermediate smoke-test or ablation, provided the final type-aware objectives and constraints remain explicit.

## 7. Dataset evidence and methodological constraints

### 7.1 Local annotation inventory from Phase 00

The earlier audit of the existing local ClipShots annotation files established:

| Local group | JSON entries / unique list entries | Declared frames | Hard-cut entries | Gradual entries |
| --- | ---: | ---: | ---: | ---: |
| `train` | 3,657 | 23,523,366 | 117,456 | 31,374 |
| `only_gradual` | 1,760 | 5,907,246 | 4,540 | 5,839 |
| `test` | 500 | 3,241,806 | 4,903 | 2,301 |
| **Total** | **5,917** | **32,672,418** | **126,899** | **39,514** |

The three filename lists matched their corresponding JSON key sets, contained no duplicate filename entries, and had no trailing newline. The audit found no exact filename overlaps between the three groups. These counts describe the audited metadata, not confirmed unique video content or decoded video availability. The reported frame numbers and transition counts are subject to the later annotation-validation policy.

The prior audit provisionally classified positive intervals with end − start = 1 as hard cuts and end − start > 1 as gradual transitions. There are 166,413 such entries across the three groups, of which 159,209 are in the development pool. Additional issues flagged in the prior audit include 109 nonpositive intervals, five provisionally out-of-bounds intervals and 2,267 records with no annotated transition (158 among the test entries). These are audit observations, not a decision to delete records. The interval format and indexing convention must be verified before determining invalidity. Empty annotations are not automatically equivalent to verified all-negative videos, especially in supplemental partial supervision.

The original ClipShots paper reports 8,298 test transitions, whereas the audited local test annotation files report 7,204 hard-plus-gradual entries. The difference is 1,094 entries. It is not established why the releases differ; the published counts must not be treated as local ground truth. Report dataset provenance, annotation file hashes, physical coverage, final valid counts and exclusions in the dedicated dataset phase.

The supplemental `only_gradual` name or README description is not sufficient proof that every cut is absent or every unannotated frame is a negative. The file set in the audit contains both cut and gradual entries. Its inclusion in the primary training experiment requires resolving annotation completeness and designing appropriate masks; otherwise use a separately documented supplemental-supervision experiment.

### 7.2 Split policy and leakage prevention

- Keep the official 500-entry local test split held out until the final configuration and evaluation procedure are frozen. Previously inspected aggregate counts are descriptive only and must not guide hyperparameter tuning.
- Build a deterministic train/validation split at the **video level**, from development groups only. Clips from one source video must never be split across training and validation.
- Audit identical names and content duplicates where feasible, including duplicate or near-duplicate videos when fingerprints permit. Exact filename disjointness alone is not proof of content disjointness.
- Verify every video against metadata: existence, decodability, frame count, frame rate or timestamp information, transition coordinate validity and any annotation masks.
- Keep valid no-transition videos in validation and test; they are necessary to penalize false positives. Do not select only videos with interesting edits.
- Record missing or corrupted videos and malformed labels explicitly, without replacing them with easier videos. The target is all 500 test entries; if complete coverage proves impossible, report the actual coverage and limitation, not a claim of full-test evaluation.
- Avoid frame-extraction explosion on shared NFS: choose a reproducible storage strategy after estimating real decoded/resized size, I/O cost, user quota and compute-node accessibility. No quota was established by the earlier empty quota command output.
- Treat supplemental supervision and synthetic data generation as separate, identifiable experimental settings.

An approximately 48.30 GB (44.99 GiB) three-part compressed archive is already present in the previous project's data/raw/clipshots directory. Its prior integrity verification predates this project and covered only the earlier selected extraction for video availability. Recheck integrity and complete membership in the dedicated data phase, and prefer read-only reuse of the archive over an unnecessary second download or concatenated intermediate. The repository code license must not be interpreted as permission to redistribute source videos.

The ultimate target is the complete usable development collection and the entire test set, subject to physical availability, annotation integrity and the decision about supplemental supervision. No dataset download or preprocessing has been performed by this phase.

## 8. Planned evaluation protocol

### 8.1 Fair baseline definition

The classical method is PySceneDetect ContentDetector, using its actual version-specific color/appearance component differences and threshold logic. It is primarily a CPU method in its reference configuration; allocating a GPU does not convert it into a GPU algorithm. It will be scheduled on an appropriate compute node, with CPU resources documented. GPU experiments refer to the neural methods, not an artificial GPU requirement for the classical baseline.

TransNet V2 will use an identified upstream version and pretrained weights. Pin code commit, framework, weight checksum and inference settings. If using the official PyTorch inference implementation rather than TensorFlow, verify the existence of that implementation at the pinned revision and compare predictions under equivalent preprocessing/decoding on a controlled fixture before treating it as equivalent. Do not infer identity merely from matching architecture names.

For the custom model, use development-only training and checkpoint selection. No baseline prediction or pretrained SBD weights enter its primary learning pipeline. Document any subsequent departure from that protocol as a separate experiment.

### 8.2 Shared event-level detection metrics

The primary comparison should be **type agnostic**, because the reference baselines do not necessarily return reliable hard/gradual class labels. Normalize every method's outputs to a common frame-coordinate event schema. A point prediction can be represented as a degenerate inclusive interval. Select a fixed overlap/tolerance rule consistent with the final annotation convention, and freeze it before test inference. Any alternate proximity tolerance or localization criterion must be reported separately.

Construct an event matching within each video such that at most one prediction is matched to one ground-truth event and vice versa. A deterministic maximum-cardinality matching with a documented tie-breaking criterion is one possible policy; do not allow several predictions to count as true positives for the same label. Explicitly test duplicate predictions, overlapping intervals, tied candidates, no-transition videos, missing predictions, boundary positions and invalid intervals.

```text
TP = number of matched event pairs
FP = number of unmatched predicted events
FN = number of unmatched ground-truth events
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2TP / (2TP + FP + FN)
```

Aggregate counts across videos for micro metrics. Report per-video or macro metrics as supplementary statistics with a defined zero-denominator convention. If one test video has neither an annotated nor a predicted event, it contributes no event counts to the micro metric, but remains part of the evaluation coverage and runtime accounting. For no-transition videos, report false-positive incidence separately where meaningful.

Break down matched ground-truth events by hard and gradual type to compute **hard-cut recall and gradual-transition recall** for all methods under the same type-agnostic matching. Do not manufacture type-specific precision and F1 for an untyped baseline. A type-aware custom detector can additionally report typed precision, recall and F1 using a separately specified typed matching rule, a confusion matrix and class support.

For interval-capable methods, analyze localization using temporal intersection over union (IoU) for eligible gradual transition intervals. The coordinate convention must be fixed; inclusive frame intervals require the appropriate +1 length convention. Report temporal localization separately from event detection. Avoid penalizing point-only baselines through an interval metric not representing their output capabilities.

A clear common protocol is more important than attaining a previously published F1. The project may additionally reproduce an upstream benchmark metric for historical comparison, but this must be labeled as a separate protocol, with no silent mixing of scores.

### 8.3 Efficiency and reproducibility

Measure the following where the method supports them:

| Measure | Required interpretation |
| --- | --- |
| Trainable parameters | Actual implementation count, including declared trainable normalization/bias parameters |
| MACs / FLOPs | Specify input resolution, temporal length, operator accounting and unsupported operations; theoretical estimate |
| Model-only inference | Warmed-up and synchronized GPU timing for neural models; explicit batch/window length, precision and scope |
| End-to-end video time | Decode, resize, transfer, model/detector, event decoding and essential output; define included steps |
| Throughput | Frames per second and real-time factor using actual processed frames and video duration |
| Peak memory | GPU allocator peak for neural model with explicit definition; distinguish device and process memory |
| Hardware/setup | GPU model, driver/framework, CPU allocation, RAM request, precision, job ID, seed and configuration |

Record whether input transfer, I/O, preprocessing, caching and model loading are included. GPU timings require synchronization or appropriate GPU timing events around measured work. Run comparable neural inference experiments on the same GPU class and software conditions where feasible and avoid cross-device speedup claims. Compare complete pipeline time for the CPU baseline separately with clear hardware disclosure; a CPU detector and a GPU neural network have different resource profiles. Repeat timing measurements as practical and report variation rather than a single arbitrary best run.

The prior 30-video study is useful only as a historical integration check: it reported F1 approximately 0.5358 for PySceneDetect and 0.7987 for TransNet V2 under the previous protocol. Those subset scores and its CPU timings cannot serve as the full-test baseline or directly support a GPU efficiency claim.

## 9. Experimental strategy and traceable requirements

### 9.1 Staged experiments

The primary work is one implemented model with two external reference baselines. Ablations are controlled changes to the same proposed model, not additional full SBD projects. The following order is suggested:

| Stage | Purpose | Selection evidence |
| --- | --- | --- |
| E0 — Data and pipeline smoke tests | Verify annotations, decoding, alignment, device use, masking and event scoring | Synthetic fixtures and small development-only samples |
| E1 — Initial learned model | Establish that a small shared spatial/temporal model can train and predict transitions | Held-out development validation; inspect errors |
| E2 — Spatial design | Compare simple standard CNN vs compact depthwise/inverted residual encoder under a fixed training/evaluation setup | Validation F1, runtime, parameters and memory |
| E3 — Temporal context | Compare a local pair/change classifier with a temporal-convolution variant; optionally compare 3/4/5 blocks | Validation event metrics and gradual recall |
| E4 — Change-feature ablation | Compare temporal model with and without explicit embedding differences | Validation metrics and efficiency |
| E5 — Supervision | Compare approved real-only training and optional supplemental/synthetic supervision | Validation, annotation mask and sampling audit |
| E6 — Frozen benchmark | Evaluate selected custom configuration plus pinned classical/deep baselines on the full verified test set | Final common protocol; no tuning |

The local comparator for E3 should receive a frame pair or an explicit adjacent-frame change representation, rather than a single independent image which cannot itself establish a discontinuity. When possible, keep feature dimensions, training data and optimization comparable, and disclose changes in parameter counts. A study may combine or omit optional ablations if resources or schedule require it; selection must be explained and test-set results must not determine which experiments are run.

For optional synthetic data, generate transitions only from training-source clips, with consistent transformations within temporal sequences. Include genuine within-shot negatives in training. Choose any generation ratio, blend duration, negative sampling or loss-class weighting on development evidence. Use fixed seeds and log the realized sampling configuration. Do not create training material from validation or test shots.

### 9.2 Functional requirements for subsequent phases

| ID | Requirement | Evidence / motivation | Verification expectation |
| --- | --- | --- | --- |
| FR01 | Maintain reproducible dataset manifests and provenance | R11; Phase 00 discrepancies | Counts, hashes, availability and integrity reports |
| FR02 | Build deterministic video-level development splits and keep test held out | R01/R02; fair evaluation | Split tests, source-disjointness audit |
| FR03 | Validate and normalize coordinates, labels, masks and frame/timestamp mapping | R11 and annotation defects | Unit tests and reviewed examples |
| FR04 | Implement a new trainable spatial encoder | R04/R05 | Shape, gradient and parameter-count tests |
| FR05 | Implement a trainable noncausal temporal model | R02/R03 | Dilation, alignment and receptive-field tests |
| FR06 | Produce dense scores and stable transition events | R01/R05/R11 | Decoder edge cases and event-schema tests |
| FR07 | Train with suitable imbalance handling and optional unknown-label masks | R01/R12 | Sampling, loss, all-masked and numerical tests |
| FR08 | Support reproducible training, checkpoint selection and resumption | R01/R02 | Smoke training, checkpoint and restore tests |
| FR09 | Implement pinned PySceneDetect and TransNet V2 adapters | Previous project; R01 | Baseline provenance and fixture checks |
| FR10 | Implement a single common event evaluator | R01/R11 | One-to-one matching and metric golden tests |
| FR11 | Execute complete test-set inference with coverage accounting | R11; project objective | Per-video records, failures, metrics for verified coverage |
| FR12 | Record efficiency and provide interpretable outputs | R04/R05; course | Timings, counts, plots and example cases |

These identifiers are the consolidated phase-level requirements, not claims that the functionality has already been implemented.

### 9.3 Non-functional and scientific requirements

| Area | Requirement |
| --- | --- |
| Correctness | Explicit temporal conventions, no cross-video context, safe label masking, invariant full/chunk inference and deterministic matching |
| Reproducibility | Versioned configs, dependency manifests, dataset hashes, seeds, checkpoint identifiers and per-run provenance |
| Resource awareness | Scheduler-managed compute, bounded CPU workers, measured storage and memory, avoid unnecessary duplicate datasets |
| Modularity | Independent data, model, training, inference, evaluation and baseline components; unit and integration test coverage |
| Scientific validity | No test-driven threshold/model selection; preserve baseline independence; explain limitations and differences from literature protocols |
| Efficiency | Compare measured model and pipeline efficiency; lightweight is a hypothesis, not a guarantee of higher GPU throughput |
| Usability | A runnable command-line inference pipeline yielding interpretable events for a supplied video, with instructions for demonstration |
| Documentation | One English Markdown report per phase with actual changes, evidence, decisions, unresolved issues and closure criteria |

## 10. Infrastructure feasibility and risks

Phase 00 confirmed access to a Slurm-managed Rocky Linux 8.10 cluster with CUDA toolkit 12.8 installed. A scheduler allocation on gn03 verified an NVIDIA Tesla V100-SXM2-32GB (compute capability 7.0, driver 570.86.10). The H100 partition exists, but an H100 allocation was not available at the time of the probe. No actual H100 model/device runtime validation was obtained. The primary design must remain executable on the verified V100 class; use H100 only where available and clearly identify the hardware. This phase did not request or occupy a GPU.

The shared filesystem has substantial total free capacity, but this is not evidence of an unlimited user quota or acceptable I/O load. Data preparations and video decoding need a resource estimate. Use scheduler jobs for heavy preprocessing, training and inference; do not consume GPU allocations for pure metadata auditing. Confirm framework builds support sm_70 and the driver/runtime combination before training. Prefer FP32 correctness and baseline smoke checks before choosing supported mixed precision; do not assume BF16 acceleration on V100. Slurm accounting was disabled in the earlier audit, making explicit job and resource logging especially important.

| Risk | Consequence | Planned mitigation / gate |
| --- | --- | --- |
| Dataset metadata differs from paper | Inconsistent reference counts and metrics | Local manifests and hashes; report both sources |
| Missing/corrupt videos or ambiguous intervals | Reduced coverage or wrong targets | Full integrity audit and documented handling |
| Partial supplemental labels | False-negative supervision | Resolve semantics or mask; separate optional experiment |
| Data leakage through duplicate sources/clips | Inflated validation/test scores | Video-level split and source/content checks |
| Strong class imbalance | Missed gradual transitions or false alarms | Sampling, masks and loss calibration on development only |
| Compact spatial representation loses information | Reduced gradual/localization accuracy | Standard CNN and pooling/context ablations if needed |
| Incorrect chunk or frame alignment | Spurious boundary errors | Fixture and full-versus-chunk consistency tests |
| Different baseline preprocessing/protocols | Invalid comparisons | Pin versions and common event schema; report timing scopes |
| Insufficient GPU compatibility or memory | Training failure | V100 smoke test, conservative batches and measured memory |
| Queue delays / NFS I/O limits | Long runtime or unreliable timings | Scheduler checkpoints, resource-aware preprocessing and timing repeats |
| Limited time or approval pending | Scope creep or premature cost | Prioritize a correct minimal implementation and frozen benchmark; optional studies later |

## 11. Phase conclusions, decisions proposed and next steps

### 11.1 Conclusions

The literature supports studying a compact 2D CNN + 1D dilated temporal convolution model, with explicit adjacent-frame embedding differences as an optional input. The approach is technically feasible in principle on the verified cluster hardware, but its actual accuracy, memory footprint, latency and best architecture are unknown until implementation and measurement.

The strongest methodological lessons are:

1. Frame changes are necessary evidence but are not equivalent to shot transitions.
2. A shared temporal context and dense predictions can address gradual events and reduce repeated computation.
3. Label completeness and evaluation details materially affect apparent SBD performance.
4. Synthetic transitions and difficult negatives can help, but benefit must be tested on held-out real data.
5. The custom model should be judged jointly on detection performance, transition behavior, localization where applicable and measured efficiency.

The project contribution will be a reproducible implemented and trained detector, an independently tested evaluation pipeline and a controlled comparison with available baselines. Surpassing TransNet V2 or a published headline number is not a prerequisite for a valid study; an honest measured trade-off is a meaningful outcome.

### 11.2 Decision candidates for the project register

The following are proposed additions or refinements to the existing decision register. Assign permanent decision IDs only after checking `docs/DECISIONS.md` against its current contents; do not duplicate or silently supersede accepted decisions.

| Candidate | Decision |
| --- | --- |
| SOTA-1 | Use classical PySceneDetect, pinned pretrained TransNet V2 and one custom trained model as the primary comparison. |
| SOTA-2 | Start with a compact shared 2D encoder and noncausal dilated 1D temporal model; treat explicit difference fusion and large context as testable design choices. |
| SOTA-3 | Use local audited ClipShots annotation files as the experiment source of truth; retain paper counts only as literature context. |
| SOTA-4 | Freeze test coverage, event matching, baseline versions and custom configuration before test evaluation; select model and thresholds using development validation. |
| SOTA-5 | Keep supplemental gradual data and synthetic augmentation conditional on label semantics and development-only evidence. |
| SOTA-6 | Use verified V100-compatible GPU experiments for neural methods and reference CPU processing for PySceneDetect; separate model-only and end-to-end timing. |
| SOTA-7 | Treat analytical parameter estimates and paper results as hypotheses/context, not local measurements. Require run-level evidence. |

### 11.3 Remaining gates

- Confirm professor approval for the new project direction before committing substantial compute/development work.
- Reconcile/update the accepted decision register and status documentation without modifying historical Phase 00/01 reports.
- Lock an experimental protocol, source provenance and evaluation policy in the relevant subsequent roadmap phases.
- Verify dataset physical coverage and annotation conventions; design valid masks and deterministic splits.
- Select a compatible GPU environment and validate it with a small scheduled job.
- Implement the model and evaluator, demonstrate functional correctness, then launch controlled experiments.

### 11.4 Phase 02 closure checklist

| Item | Result |
| --- | --- |
| Review of five direct SBD papers | Completed |
| Review of two architecture papers | Completed |
| Course connection and problem formulation | Completed |
| Comparison and design implications | Completed |
| Preliminary spatial/temporal architecture and analytical size estimate | Completed as design study |
| Dataset discrepancies, evaluation and leakage constraints | Documented |
| Functional and scientific requirements, staged experiments and risks | Documented |
| Report import into cluster repository | Pending user verification |
| Update README, ROADMAP, STATUS and decision register as applicable | Pending |
| Phase 02 Git closure checkpoint | Pending |
| New model implementation, training or full benchmark | Not part of this phase |

No change to the historical Phase 00/01 reports or earlier repository is required. The next development phase must follow the actual repository roadmap and approval constraints rather than the report inventing a new phase sequence.

## 12. References

### Reviewed manuscripts

- **[R01]** Tomáš Souček and Jakub Lokoč. *TransNet V2: An effective deep network architecture for fast shot transition detection*. 2020. arXiv:2008.04838v1. <https://arxiv.org/abs/2008.04838>. Supplied manuscript: `2008.04838v1.pdf`.
- **[R02]** Tomáš Souček, Jaroslav Moravec and Jakub Lokoč. *TransNet: A deep network for fast detection of common shot transitions*. 2019. arXiv:1906.03363v1. <https://arxiv.org/abs/1906.03363>. Supplied manuscript: `1906.03363v1.pdf`.
- **[R03]** Shaojie Bai, J. Zico Kolter and Vladlen Koltun. *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*. 2018. arXiv:1803.01271v2. <https://arxiv.org/abs/1803.01271>. Supplied manuscript: `1803.01271v2.pdf`.
- **[R04]** Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov and Liang-Chieh Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018; supplied arXiv revision dated March 2019, arXiv:1801.04381v4. <https://arxiv.org/abs/1801.04381>. Supplied manuscript: `1801.04381v4.pdf`.
- **[R05]** Michael Gygli. *Ridiculously Fast Shot Boundary Detection with Fully Convolutional Neural Networks*. 2017. arXiv:1705.08214v1. <https://arxiv.org/abs/1705.08214>. Supplied manuscript: `1705.08214v1.pdf`.
- **[R11]** Shitao Tang, Litong Feng, Zhanghui Kuang, Yimin Chen and Wei Zhang. *Fast Video Shot Transition Localization with Deep Structured Models*. 2018. arXiv:1808.04234v1. <https://arxiv.org/abs/1808.04234>. Supplied manuscript: `1808.04234v1.pdf`.
- **[R12]** Ahmed Hassanien, Mohamed Elgharib, Ahmed Selim, Sung-Ho Bae, Mohamed Hefeeda and Wojciech Matusik. *Large-scale, Fast and Accurate Shot Boundary Detection through Spatio-temporal Convolutional Neural Networks*. 2017. arXiv:1705.03281v2. <https://arxiv.org/abs/1705.03281>. Supplied manuscript: `1705.03281v2.pdf`.

### Additional project sources

- Multimedia course, Lecture 4 (`MML-lez4.pdf`, PDF page 54 onward); Lecture 5 (`MML-lez5.pdf`, PDF pages 1–22). Università degli Studi di Napoli Parthenope.
- PySceneDetect software repository: <https://github.com/Breakthrough/PySceneDetect>. Version and ContentDetector configuration to be pinned in the baseline phase.
- TransNet V2 code and pretrained model: <https://github.com/soCzech/TransNetV2>. Exact code/weights and backend to be verified and pinned in the baseline phase.
- ClipShots dataset repository: <https://github.com/Tangshitao/ClipShots>. Local annotation version and file hashes to be recorded during dataset preparation.
- Project audit: `docs/phases/00_cluster_resource_audit.md`.
- Project initialization: `docs/phases/01_repository_initialization.md`.
- Project planning sources: `README.md`, `docs/PROJECT_CONTEXT.md`, `docs/ROADMAP.md`, `docs/DECISIONS.md`, `docs/STATUS.md`.

---

**Evidence boundary:** This document consolidates the completed literature discussion and earlier metadata/resource audit. Bibliographic names and principal paper tables were cross-checked against the supplied manuscripts. In particular, the ClipShots paper author is Zhanghui Kuang (not Zhangkui Kuang, as written in the earlier report). All proposed design and evaluation choices remain subject to the later protocol and implementation phases. No training, GPU benchmark, repository commit or full-video coverage validation is asserted for Phase 02.
