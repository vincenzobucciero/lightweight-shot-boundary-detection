#!/bin/bash

set -euo pipefail

PYTHON="$HOME/.micromamba/envs/sbd-torch/bin/python"

echo "========== INSTALLING PREPROCESSING DEPENDENCY =========="

"$PYTHON" -m pip install \
    --no-deps \
    --only-binary=:all: \
    "opencv-python-headless==4.12.0.88"

echo "========== DEPENDENCY VALIDATION =========="

"$PYTHON" -m pip check

echo "========== INTEGRATED RUNTIME VALIDATION =========="

"$PYTHON" - <<'PY'
import sys
import subprocess

from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
import cv2

from shot_detection.data.dataset import ClipShotsWindowDataset
from shot_detection.data.collate import iter_batches
from shot_detection.models.configuration import build_model_and_loss

assert sys.version_info[:3] == (3, 10, 22)
assert np.__version__ == "2.2.6"
assert torch.__version__ == "2.14.1+cu126"
assert version("opencv-python-headless") == "4.12.0.88"

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("OpenCV:", cv2.__version__)

media_root = Path.home() / ".micromamba/envs/sbd-ml/bin"

for name in ("ffmpeg", "ffprobe"):

    executable = media_root / name

    output = subprocess.check_output(
        [str(executable), "-version"],
        text=True
    )

    first_line = output.splitlines()[0]

    assert first_line.startswith(
        name + " version 9.0.2"
    )

    print(first_line)
    print("Executable:", executable)

frame = np.zeros(
    (128, 128, 3),
    dtype=np.uint8
)

resized = cv2.resize(
    frame,
    (64, 36),
    interpolation=cv2.INTER_AREA
)

tensor = torch.from_numpy(resized)

assert tuple(tensor.shape) == (36, 64, 3)
assert tensor.dtype == torch.uint8

print("PASS: OpenCV, NumPy and PyTorch interoperability.")
print("PASS: existing FFmpeg and FFprobe executables.")
print("PASS: dataset, collation and model imports.")
print("PASS: framework versions preserved.")
PY
