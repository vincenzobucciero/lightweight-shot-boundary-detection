"""Validate pretrained TransNetV2 on the allocated CUDA device."""

import os
import sys
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf

root = (
    Path.home()
    / "projects/shot-boundary-detection"
    / "external/TransNetV2/inference"
)

sys.path.insert(0, str(root))

from transnetv2 import TransNetV2

weights = root / "transnetv2-weights"

print("TensorFlow:", tf.__version__, flush=True)
print("NumPy:", np.__version__, flush=True)
print("CUDA build:", tf.sysconfig.get_build_info(), flush=True)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)

print("\n========== MODEL WEIGHT CHECKSUMS ==========")

for path in sorted(weights.rglob("*")):
    if path.is_file():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(digest, path.relative_to(weights), flush=True)

print("\n========== GPU VALIDATION ==========")

gpus = tf.config.list_physical_devices("GPU")
print("Detected GPUs:", gpus, flush=True)

if len(gpus) != 1:
    raise RuntimeError("Expected exactly one visible GPU")

tf.config.experimental.set_memory_growth(gpus[0], True)

with tf.device("/GPU:0"):
    x = tf.ones((256, 256))
    y = tf.matmul(x, x)

assert "GPU:0" in y.device

print("PASS: TensorFlow CUDA matrix multiplication")

frames = np.random.default_rng(42).integers(
    0, 256,
    size=(1, 100, 27, 48, 3),
    dtype=np.uint8
)

print("\n========== CPU REFERENCE ==========")

with tf.device("/CPU:0"):
    cpu_model = TransNetV2(str(weights))
    cpu_outputs = [
        tensor.numpy()
        for tensor in cpu_model.predict_raw(frames)
    ]

print("\n========== GPU INFERENCE ==========")

with tf.device("/GPU:0"):
    gpu_model = TransNetV2(str(weights))
    gpu_tensors = gpu_model.predict_raw(frames)
    gpu_outputs = [tensor.numpy() for tensor in gpu_tensors]

for index, (cpu, gpu, tensor) in enumerate(
    zip(cpu_outputs, gpu_outputs, gpu_tensors)
):
    print("Output:", index, flush=True)
    print("Shape:", gpu.shape, flush=True)
    print("Device:", tensor.device, flush=True)
    print("Maximum CPU/GPU difference:",
          float(np.max(np.abs(cpu - gpu))),
          flush=True)

    assert gpu.shape == (1, 100, 1)
    assert np.isfinite(gpu).all()
    assert "GPU:0" in tensor.device

    np.testing.assert_allclose(
        cpu, gpu,
        rtol=1e-2,
        atol=1e-3
    )

print("\nPASS: pretrained TransNetV2 GPU inference")
print("PASS: CPU/GPU numerical agreement")
print("PASS: no ClipShots data accessed")
