# Lightweight SBD

**A lightweight spatiotemporal neural network for video shot boundary detection.**

Detect hard cuts and gradual transitions with a custom PyTorch CNN–TCN architecture trained from scratch on ClipShots.

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-257A57)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-ClipShots-505A69)](https://github.com/Tangshitao/ClipShots)

[Architecture](#architecture) · [Benchmark](#benchmark) · [Quick start](#quick-start) · [Reproducibility](#reproducibility) · [Technical report](reports/technical_report/lightweight_sbd_technical_report.pdf)

| **183,474** | **73.73%** | **2,784.97** |
| :---: | :---: | :---: |
| Trainable parameters | Typed event F1 | Median end-to-end FPS |
| **97.6% fewer parameters** than TransNetV2 | **+6.35 percentage points** vs. TransNetV2 | **1.51×** TransNetV2 throughput |

The F1 results are measured on all 500 official ClipShots test videos using the project's common event-matching protocol. Throughput is measured separately on 12 development-validation videos, three repetitions, with the neural methods on an NVIDIA Tesla V100-SXM2-32GB. These results are specific to the tested configurations and environment.

![Accuracy and throughput comparison of PySceneDetect, TransNetV2 and Lightweight SBD](docs/evidence/phase15/accuracy_efficiency.png)

## Why this project?

Shot boundary detection divides a video into meaningful shots, enabling downstream video indexing, summarization, retrieval and keyframe extraction. Hard cuts are abrupt; gradual transitions extend across several frames and are often more difficult to distinguish from motion or illumination changes.

This project explores how far a compact, explicitly temporal architecture can go without relying on a large pretrained visual backbone. It implements the full workflow: video preprocessing, deterministic data splitting, neural model design, GPU training, validation-only calibration, comparative evaluation and error analysis.

## Architecture

The model processes RGB frames at **64 × 36** resolution without temporal subsampling. A shared lightweight spatial CNN creates a 128-dimensional embedding per frame. The embedding and its absolute difference from the preceding real frame are fused, projected to 64 channels and passed through a noncausal residual temporal convolutional network (TCN).

```mermaid
flowchart TD
    A["RGB video · 64 × 36"] --> B["Shared framewise CNN<br/>Inverted residual blocks"]
    B --> C["128-d embedding"]
    C --> D["Adjacent embedding difference<br/>|e(t) − e(t−1)|"]
    C --> E["Concatenate + project to 64 channels"]
    D --> E
    E --> F["Residual TCN<br/>Dilations 1, 2, 4, 8, 16"]
    F --> G["Two independent logits"]
    G --> H["Core extraction + video-level stitching"]
    H --> I["Sigmoid + event decoding"]
    I --> J["Hard cuts"]
    I --> K["Gradual intervals"]
```

| Component | Configuration |
|---|---|
| Spatial encoder | Shared inverted-residual CNN, GroupNorm, global average pooling |
| Temporal fusion | Frame embeddings + absolute adjacent-frame differences |
| Temporal network | Five residual blocks, two kernel-3 convolutions per block |
| Receptive field | 126 raw frames (125 fused feature positions) |
| Temporal window | 256 frames = 63 left context + 131 core + 62 right context |
| Classification | Independent hard-cut and gradual-transition logits |
| Training loss | Masked, class-weighted BCE-with-logits |

Intermediate masking isolates virtual frames. Only core outputs are retained and stitched, so increasing video length does not require the entire video to be held as model input. Full-sequence and chunked numerical equivalence was validated on synthetic sequences and a real development video.

[Detailed architecture](docs/MODEL_ARCHITECTURE.md) · [Model implementation](src/shot_detection/models/lightweight_sbd.py) · [Frozen architecture](configs/model/lightweight_sbd_v1.json)

## Benchmark

### Detection accuracy

**Official ClipShots test split:** 500 videos, 3,241,806 decoded frames and 7,204 valid reference transitions.

| Method | Hard-cut F1 | Gradual F1 | Macro F1 | Typed micro F1 | Type-agnostic micro F1 |
|---|---:|---:|---:|---:|---:|
| PySceneDetect · B01 | 66.09% | 0.00% | 33.05% | 55.21% | 61.55% |
| TransNetV2 · B02 | 68.79% | **63.40%** | 66.10% | 67.37% | 72.18% |
| **Lightweight SBD · M01** | **79.66%** | 61.70% | **70.68%** | **73.73%** | **75.28%** |

All methods used the same reference set and maximum-cardinality one-to-one inclusive-overlap event matching. The typed score requires matching transition types. Macro F1 equally weights hard-cut and gradual F1; micro F1 aggregates event counts. This project protocol is not necessarily identical to the published ClipShots evaluator.

All threshold and checkpoint selection was performed on the development-validation split. Five invalid test reference intervals were excluded under the predefined geometry rule; no test videos were excluded. The PySceneDetect baseline is configured as a hard-cut-only ContentDetector.

Lightweight SBD improves hard-cut F1 by **10.87 percentage points** relative to the calibrated TransNetV2 baseline. TransNetV2 retains a higher gradual-transition F1, an important limitation of the proposed model.

[Official benchmark report](docs/phases/14_full_comparative_benchmark.md) · [Machine-readable results](docs/evidence/phase14/official_test/summary.json) · [Frozen protocol](configs/evaluation/common_benchmark_v1.json)

### Computational efficiency

| Method | Device | Trainable parameters | Median FPS |
|---|---|---:|---:|
| PySceneDetect | CPU | 0 (non-neural) | 1,456.11 |
| TransNetV2 | V100 | 7,616,258 | 1,846.33 |
| **Lightweight SBD** | V100 | **183,474** | **2,784.97** |

![Repeated computational efficiency measurements](docs/evidence/phase15/efficiency_comparison.png)

The neural methods were measured in the same V100 allocation. End-to-end timing includes decoding, inference and event conversion, not model loading or evaluation. CPU and GPU deployments are not equivalent hardware comparisons. The proposed model's operational GPU allocator peak was larger than TransNetV2's; fewer parameters do not imply lower peak inference memory.

[Efficiency analysis](docs/phases/15_computational_efficiency_analysis.md) · [Detailed measurements](docs/evidence/phase15/summary.json)

## Training

Training used 3,273 primary development-training videos and 364 separate validation videos. The 1,752 eligible supplemental candidates were not used for this run. The model was trained from scratch for eight full epochs on one V100 in approximately 22 hours.

| Optimizer | Batch size | Learning rate | Precision | Updates |
|---|---:|---:|---|---:|
| AdamW | 16 | 0.0003 | FP32 | 81,360 |

![Training curves across eight epochs](docs/evidence/phase12/training_curves.png)

The final checkpoint (epoch 8) and event-decoding settings were selected from 600 validation-only combinations across epochs 6 and 8. The frozen hard/gradual thresholds are 0.9 and 0.7, with a gradual merge gap of two frames.

[Training report](docs/phases/12_full_training.md) · [Training configuration](configs/training/full_24h_v1.json) · [Selected model configuration](configs/model/lightweight_sbd_trained_v1.json)

## Quick start

### Exercise the architecture with synthetic input

Use a compatible Python/PyTorch environment. The original implementation was validated with Python 3.10.22, PyTorch 2.14.1+cu126, NumPy 2.2.6 and OpenCV 4.12.0. See the [environment files](environments/) for the original specifications; a clean rebuild on arbitrary hardware has not been certified.

```bash
git clone https://github.com/vincenzobucciero/lightweight-shot-boundary-detection.git
cd lightweight-shot-boundary-detection

# In the compatible environment of your choice:
python -m pip install -e .
```

```python
import torch
from shot_detection.models.lightweight_sbd import LightweightSBD

model = LightweightSBD().eval()

# One example sequence of eight RGB frames (B, T, C, H, W).
frames = torch.zeros(1, 8, 3, 36, 64, dtype=torch.uint8)
input_mask = torch.ones(1, 8, dtype=torch.bool)
frame_indices = torch.arange(8).unsqueeze(0)

with torch.inference_mode():
    logits = model(frames, input_mask, frame_indices)

print(logits.shape)  # torch.Size([1, 8, 2])
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
# 183474
```

This example uses **untrained weights** and demonstrates the model interface, not trained detection quality.

### Reproduce the experiments

Follow the [reproducibility guide](docs/REPRODUCIBILITY.md) for environments, dataset preparation, original Slurm workflows, checkpoints and the fixed validation-video demonstration. The original environment paths are documented as historical evidence, not universal installation paths.

The repository does not bundle ClipShots videos, third-party model weights, the trained checkpoint or bulk runtime logs. The archived configurations and recovery manifest identify the required external materials. Full experimental replay requires access to those materials. The included demonstration procedure is a fixed validation replay, not an arbitrary-video inference CLI.

## What the repository contains

| Directory | Purpose |
|---|---|
| [src/shot_detection](src/shot_detection/) | Model, video processing, datasets, losses and event metrics |
| [configs](configs/) | Frozen architecture, training and evaluation configurations |
| [scripts](scripts/) | Data preparation, training, calibration and evaluation entrypoints |
| [slurm](slurm/) | Cluster execution scripts |
| [environments](environments/) | Original dependency specifications and inventories |
| [tests](tests/) | Automated regression tests |
| [docs](docs/) | Technical documentation, phase reports and compact experimental evidence |
| [reports](reports/) | Scientific report, source files and presentation |

The final archival audit passed **195 unit tests**, **1,620 decoder/reference equivalence cases** and an exact replay of the selected validation video's probabilities. Archived results were recomputed from the retained prediction artifacts within the project audit; full training was not repeated.

## Limitations and future work

- Gradual-transition detection remains challenging, particularly the false-positive rate.
- Only one full training seed was evaluated; controlled architectural ablations were deferred.
- Results are limited to ClipShots, the selected configurations and the common project evaluator.
- The model is noncausal and targets offline video analysis rather than zero-lookahead streaming.
- The archived environment and checkpoint dependencies limit out-of-the-box reproducibility on other machines.

[Error analysis and qualitative review](docs/phases/16_error_analysis.md) · [Final validation](docs/phases/17_reproducibility_and_final_validation.md)

## Read the work

- [Scientific and technical report (PDF)](reports/technical_report/lightweight_sbd_technical_report.pdf)
- [Project presentation (PPTX)](reports/presentation/lightweight_sbd_presentation.pptx)
- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Technical decisions](docs/DECISIONS.md)
- [Development roadmap and status](docs/STATUS.md)

## Author and acknowledgments

**Vincenzo Bucciero**

MSc in Machine Learning & Big Data · University of Naples Parthenope

Multimedia course project, 2026.

The original neural architecture and experimental implementation are the contribution of this project. The following external works provide the dataset and comparative baselines:

- [ClipShots](https://github.com/Tangshitao/ClipShots) — dataset and original research.
- [TransNetV2](https://github.com/soCzech/TransNetV2) — pretrained neural baseline ([MIT license](https://github.com/soCzech/TransNetV2/blob/master/LICENSE)).
- [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — classical baseline ([BSD 3-Clause license](https://github.com/Breakthrough/PySceneDetect/blob/main/LICENSE)).

See the technical report for the full scientific references.

## License

The project's original source code and accompanying original documentation are released under the [MIT License](LICENSE). Third-party software, datasets, video content and third-party weights remain subject to their own respective licenses and rights. No rights to redistribute those external materials are granted by this repository.
