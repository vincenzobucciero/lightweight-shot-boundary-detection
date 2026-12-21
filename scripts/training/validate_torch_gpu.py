"""Validate PyTorch GPU compatibility using synthetic operations."""

import os
import socket

import numpy as np
import torch
import torch.nn as nn


print("========== EXECUTION ENVIRONMENT ==========")

print("Hostname:", socket.gethostname())
print("Slurm job ID:", os.environ.get("SLURM_JOB_ID"))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("PyTorch:", torch.__version__)
print("Compiled CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())

assert os.environ.get("SLURM_JOB_ID"), "Slurm allocation required"
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "Expected exactly one visible GPU"

torch.set_num_threads(2)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

device = torch.device("cuda:0")

properties = torch.cuda.get_device_properties(device)
capability = torch.cuda.get_device_capability(device)
architectures = torch.cuda.get_arch_list()

print("\n========== GPU PROPERTIES ==========")

print("GPU:", properties.name)
print("Compute capability:", capability)
print("Total memory GiB:", properties.total_memory / 1024**3)
print("Compiled architectures:", architectures)

assert capability == (7, 0), "Expected Volta GPU for this validation"
assert "sm_70" in architectures, "Native Volta architecture missing"

print("PASS: GPU visibility and Volta support.")

print("\n========== MATRIX MULTIPLICATION ==========")

a = torch.arange(
    1, 17,
    dtype=torch.float32
).reshape(4, 4)

b = torch.arange(
    17, 33,
    dtype=torch.float32
).reshape(4, 4)

reference = a @ b
result = a.to(device) @ b.to(device)

torch.cuda.synchronize()

assert torch.equal(result.cpu(), reference)

print("PASS: CPU/GPU matrix result equivalence.")

print("\n========== NUMPY INTEROPERABILITY ==========")

array = np.arange(16, dtype=np.float32)

tensor = torch.from_numpy(array).to(device)

np.testing.assert_array_equal(
    tensor.cpu().numpy(),
    array
)

print("PASS: NumPy to CUDA tensor transfer.")

print("\n========== SYNTHETIC SPATIAL OPERATIONS ==========")

spatial = nn.Sequential(
    nn.Conv2d(
        3, 16, kernel_size=3,
        stride=2, padding=1,
        bias=False
    ),
    nn.GroupNorm(8, 16),
    nn.ReLU6(),
    nn.Conv2d(
        16, 16, kernel_size=3,
        padding=1, groups=16,
        bias=False
    ),
    nn.GroupNorm(8, 16),
    nn.ReLU6(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(16, 64, bias=False)
).to(device)

frames = torch.randn(
    64, 3, 36, 64,
    device=device,
    dtype=torch.float32
)

features = spatial(frames)

assert features.shape == (64, 64)
assert torch.isfinite(features).all()

print("Feature shape:", tuple(features.shape))
print("PASS: spatial convolution, depthwise convolution and GroupNorm.")

print("\n========== SYNTHETIC TEMPORAL OPERATIONS ==========")

temporal = nn.Conv1d(
    64, 64,
    kernel_size=3,
    dilation=16,
    padding=16,
    bias=False
).to(device)

normalization = nn.LayerNorm(64).to(device)
head = nn.Linear(64, 2).to(device)

sequence = features.unsqueeze(0)

sequence = temporal(
    sequence.transpose(1, 2)
).transpose(1, 2)

sequence = normalization(sequence)

logits = head(sequence)

assert logits.shape == (1, 64, 2)
assert torch.isfinite(logits).all()

print("Logit shape:", tuple(logits.shape))
print("PASS: dilated temporal convolution and LayerNorm.")

print("\n========== BACKWARD PASS ==========")

targets = torch.zeros_like(logits)
targets[:, 10, 0] = 1.0
targets[:, 20:25, 1] = 1.0

loss = nn.BCEWithLogitsLoss()(logits, targets)

assert torch.isfinite(loss)

loss.backward()

parameters = [
    *spatial.parameters(),
    *temporal.parameters(),
    *normalization.parameters(),
    *head.parameters()
]

assert all(p.grad is not None for p in parameters)
assert all(torch.isfinite(p.grad).all() for p in parameters)

torch.cuda.synchronize()

print("Synthetic loss:", loss.item())
print("Parameter tensors with gradients:", len(parameters))

print("PASS: backward pass and finite GPU gradients.")

print("\n========== MEMORY OBSERVATION ==========")

print(
    "Allocated memory MiB:",
    torch.cuda.memory_allocated() / 1024**2
)

print(
    "Peak allocated memory MiB:",
    torch.cuda.max_memory_allocated() / 1024**2
)

print("\n========== FINAL SUMMARY ==========")
print("PASS: PyTorch CUDA execution.")
print("PASS: native Volta support.")
print("PASS: NumPy interoperability.")
print("PASS: required spatial and temporal operations.")
print("PASS: synthetic backward pass.")
print("PASS: GPU environment validation completed.")
