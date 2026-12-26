# Reproducibility and execution guide

## 1. Scope

This repository preserves the original lightweight SBD implementation, its frozen configuration,
experimental reports, compact evidence and executable Slurm entrypoints. Phase 17 verified
the archived results and a deterministic validation-video replay; it did not independently rebuild
the environments, rehash every video payload, repeat training, or rerun official-test inference.
Use the release checkpoint containing Phase 17 or a later compatible checkpoint. The verified
training snapshot is `1dcde81182bf6b40ac2a90b1d7d16d63dee2ba32`; the pre-audit
snapshot is `fac9ad3702551a811614c772eed1f09d6a5fada6`.

## 2. Required materials and layout

| Item | Location on the original cluster |
|---|---|
| Repository | `$HOME/projects/lightweight-shot-boundary-detection` |
| Authorized ClipShots video snapshot and manifests | `$HOME/datasets/clipshots` |
| Original baseline repository and external checkouts | `$HOME/projects/shot-boundary-detection/external` |
| Environments | `$HOME/.micromamba/envs/sbd-ml`, `sbd-torch`, `sbd-transnet-gpu` |
| Selected trained checkpoint | `logs/training/full_24h_v1/epoch_0008.pt` |
| Frozen benchmark protocol | `configs/evaluation/common_benchmark_v1.json` |

The Git repository alone is not a self-contained executable release. Preserve the authorized
dataset, checkpoints and external log archives separately. No dataset frames or pretrained
third-party weights are redistributed by Git. See [the recovery manifest](evidence/phase17/recovery_manifest.json)
for root-relative paths, digests and byte sizes of required and reviewed artifacts, and the
Phase 03--05 reports for acquisition, split and preprocessing details. The manifest is not a
full payload inventory; the canonical dataset manifest identifies all 5,917 source records.
Do not download replacements or change manifest hashes silently.

From the project directory, confirm the selected weights and frozen protocol:

```bash
sha256sum -c <<'CHECKSUMS'
7a249cf2980f33fe6a71a1726b146b9cf3d6f1575633eca2b48724a6b2d7ce4e  logs/training/full_24h_v1/epoch_0008.pt
941aa442bd6d19cfecea341f768890b243f34c27c663e195fb16a77876617299  configs/evaluation/common_benchmark_v1.json
CHECKSUMS
```

## 3. Software environments

Use the original Linux x86-64 cluster environment with FFmpeg/FFprobe from `sbd-ml`,
Python 3.10.22, PyTorch 2.14.1+cu126, CUDA-enabled V100 execution and the original OpenCV/NumPy
versions. For TransNetV2 use the dedicated TensorFlow 2.15.1 GPU environment; PySceneDetect
uses the pinned external checkout in the CPU environment.

- Inspect `environments/create_sbd_torch.sh`, `environments/extend_sbd_torch_preprocessing.sh`,
  the environment YAML, pip requirements and explicit conda inventories before rebuilding.
  These record the original framework creation and preprocessing extension.
- `environments/requirements-transnet-gpu.txt` and the TransNet GPU conda/pip inventories
  describe the separate baseline runtime.
- The [observed final environments](evidence/phase17/audit/environments.json) record conda
  package builds and installed pip versions for all three active environments.
- Install the local package with the intended environment and repository as needed, or
  set `PYTHONPATH="$PWD/src"`. The scripts expect the layout above; the audit additionally
  checks the previous repository's checkpoint and unchanged working tree.

A fresh rebuild, portability across different drivers/devices, and package availability
are not independently certified. Do not mix the two GPU frameworks in a single environment.
Review environment scripts before execution; do not overwrite existing validated environments.

## 4. Automated software checks

```bash
cd "$HOME/projects/lightweight-shot-boundary-detection"
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
micromamba run -n sbd-ml python -m unittest discover -s tests/unit -q
micromamba run -n sbd-ml python scripts/evaluation/validate_event_reference.py
```

The expected counts are 195 tests and 1,620 production/reference decoding cases.
The intentional corrupt-gzip negative test may emit a CRC diagnostic while still passing.

## 5. Executable validation demonstration

The Phase 08 validation video `z6sDFFmSosetVMI1Jn4NVQ__.mp4` is predetermined, not chosen
by test-set performance. It has 1128 decoded frames.
The script verifies the frozen configuration, original checkpoint, decoder hashes,
input video content, expected probabilities and event coordinates. Reference annotations are
used for diagnostics only. It writes one silent annotated video at 25 fps (illustrative
playback rate, not original VFR timestamps), probability timeline, event JSON and scores.

```bash
mkdir -p logs
sbatch slurm/evaluation/final_validation_gpu.sbatch \
  --output "logs/evaluation/final_validation_v1/demo_replay_$(date +%Y%m%d_%H%M%S)"
```

Check the job log and output summary for PASS; output paths must be unused.
The original successful result remains in `logs/evaluation/final_validation_v1/demo/`.
The demo reuses the saved validation probability and event archives; it is not a generic
arbitrary-video CLI and does not access the official test for new inference.

## 6. Re-run the archival audit without overwriting existing evidence

The audit writes to the fixed, initially absent directory
`logs/evaluation/final_validation_v1/audit`. Use a separate Git worktree with a clean
working tree, access to the authorized external dataset and the necessary original log
artifacts copied from the original project. Do not rerun it in a directory with existing
audit results. The recovery manifest lists original repository-external inputs.

Example on the same cluster, with sufficient storage and the current Phase 17 release
already committed:

```bash
ORIGINAL="$HOME/projects/lightweight-shot-boundary-detection"
REPLAY="$HOME/projects/lightweight-sbd-audit-replay"
git -C "$ORIGINAL" worktree add --detach "$REPLAY" HEAD
"$HOME/.micromamba/envs/sbd-ml/bin/python" - "$ORIGINAL" "$REPLAY" <<'PYREPLAY'
import json
import shutil
import sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
manifest = json.loads((src / "docs/evidence/phase17/recovery_manifest.json").read_text())
for item in manifest["artifacts"]:
    if item["scope"] != "repository_external":
        continue
    rel = item["path"]
    if rel.startswith("logs/evaluation/final_validation_v1/"):
        continue
    a, b = src / rel, dst / rel
    b.parent.mkdir(parents=True, exist_ok=True)
    if b.exists():
        raise RuntimeError("Unexpected existing path: " + str(b))
    shutil.copy2(a, b)
PYREPLAY
cd "$REPLAY"
mkdir -p logs
sbatch slurm/evaluation/final_validation_cpu.sbatch
```

The audit rechecks the Phase 16 snapshot, environment inventory, manifests and active
video paths, checkpoint and archived metric agreement. No official-test inference is run.
The source audit script verifies an ancestor checkpoint and allows later coordination
documentation updates only; preserve other original files. The worktree recipe is provided
for recovery, not an additional executed validation.

## 7. Optional training reproduction (not run in Phase 17)

The original 8-epoch run used the exhaustive development training role, full validation,
batch size 16, one V100 and approximately a 24-hour allocation, with 81,360 updates.
A repeat requires a new allocation and disk space. Work in a separate historical worktree
at the training snapshot, with the original code signature, dataset and environments.
Later evaluation modules change the whole-source signature of the training script.
Do not resume into the original run folder or overwrite its checkpoints.

Verify source hashes against the saved `training_signature.code_sha256` in the audit summary
and the historical training metadata before launching. The original Slurm entrypoint accepts
a configuration and new run directory; example from that historical snapshot:

```bash
export PYTHONPATH="$PWD/src"
mkdir -p logs
sbatch --time=24:00:00 slurm/training/train_lightweight_sbd.sbatch \
  configs/training/full_24h_v1.json logs/training/reproduction_v1
```

New runs require a suitable resource allocation. Exact retraining or cross-device bitwise
reproduction has not been established. Threshold selection was performed solely on the
original validation split; the frozen official test must never be used for tuning.

## 8. Reference evidence and limits

- [Training and calibration](phases/12_full_training.md)
- [Official benchmark](phases/14_full_comparative_benchmark.md)
- [Efficiency protocol](phases/15_computational_efficiency_analysis.md)
- [Error analysis](phases/16_error_analysis.md)
- [Final validation](phases/17_reproducibility_and_final_validation.md)
- [Audit summary](evidence/phase17/audit/summary.json)
- [Demo summary](evidence/phase17/demo/summary.json)

The project retains all reservations, including deferred ablations, single-run training,
the one unavailable source video, invalid annotation intervals, limited qualitative cases,
and device-dependent timing. No generalization, causal robustness or clean-rebuild claim
is derived from the exact replay of one validation video.
