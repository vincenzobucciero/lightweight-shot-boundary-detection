"""Smoke validation of the classification head and masked loss."""

import math

import torch

from shot_detection.models.classification_head import ClassificationHead
from shot_detection.training.losses import (
    MaskedBinaryCrossEntropy,
    DEFAULT_POSITIVE_WEIGHTS
)


torch.manual_seed(42)
torch.set_num_threads(1)

head = ClassificationHead()

print("========== CLASSIFICATION HEAD ==========")

parameters = sum(
    p.numel()
    for p in head.parameters()
    if p.requires_grad
)

assert parameters == 130

assert head.projection.weight.numel() == 128
assert head.projection.bias.numel() == 2

features = torch.randn(2, 256, 64)

with torch.no_grad():
    logits = head(features)

assert logits.shape == (2, 256, 2)
assert torch.isfinite(logits).all()

print("Output shape:", tuple(logits.shape))
print("Kernel weights:", head.projection.weight.numel())
print("Bias parameters:", head.projection.bias.numel())
print("Total trainable parameters:", parameters)

print("PASS: actual head parameter count.")

print("\n========== INDEPENDENT LOGITS ==========")

with torch.no_grad():

    head.projection.weight.zero_()

    head.projection.bias.copy_(
        torch.tensor([-2.0, 3.0])
    )

    output = head(
        torch.zeros(1, 1, 64)
    )

torch.testing.assert_close(
    output,
    torch.tensor([[[-2.0, 3.0]]])
)

print("PASS: outputs are raw independent logits.")

print("\n========== WEIGHTED MASKED LOSS ==========")

criterion = MaskedBinaryCrossEntropy()

print(
    "Positive weights:",
    criterion.positive_weights.tolist()
)

logits = torch.tensor([[
    [0.0, 0.0],
    [1.0, -1.0],
    [-2.0, 2.0],
    [float("nan"), float("nan")]
]], dtype=torch.float64, requires_grad=True)

targets = torch.tensor([[
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, 1.0],
    [float("nan"), float("nan")]
]], dtype=torch.float64)

mask = torch.tensor([[
    [True, True],
    [True, False],
    [True, True],
    [False, False]
]])

loss = criterion(
    logits,
    targets,
    mask
)

assert loss is not None
assert torch.isfinite(loss)

def softplus(x):
    return max(0.0, x) + math.log1p(
        math.exp(-abs(x))
    )


channel_means = []

for channel in range(2):

    values = []

    for position in range(logits.shape[1]):

        if not mask[0, position, channel]:
            continue

        z = logits.detach()[0, position, channel].item()
        y = targets[0, position, channel].item()

        weight = DEFAULT_POSITIVE_WEIGHTS[channel]

        values.append(
            (1 - y) * softplus(z)
            + weight * y * softplus(-z)
        )

    channel_means.append(
        sum(values) / len(values)
    )

reference = sum(channel_means) / len(channel_means)

assert math.isclose(
    loss.item(),
    reference,
    rel_tol=1e-10,
    abs_tol=1e-10
)

print("PyTorch loss:", loss.item())
print("Analytical reference:", reference)

print("PASS: weighted masked loss equals analytical reference.")

print("\n========== MASKED GRADIENTS ==========")

loss.backward()

assert logits.grad is not None
assert torch.isfinite(logits.grad).all()

assert torch.count_nonzero(
    logits.grad[~mask]
).item() == 0

assert torch.count_nonzero(
    logits.grad[mask]
).item() > 0

print("PASS: masked logits receive exactly zero gradient.")
print("PASS: NaN values at unknown positions do not affect the loss.")

print("\n========== INACTIVE CHANNEL ==========")

single_mask = torch.tensor([[
    [True, False]
]])

single_logits = torch.zeros(
    1, 1, 2,
    dtype=torch.float64
)

single_targets = torch.zeros_like(
    single_logits
)

single_loss = criterion(
    single_logits,
    single_targets,
    single_mask
)

assert math.isclose(
    single_loss.item(),
    math.log(2),
    rel_tol=1e-10
)

print("PASS: inactive channel excluded from reduction.")

print("\n========== ALL-MASKED BATCH ==========")

empty_loss = criterion(
    single_logits,
    single_targets,
    torch.zeros_like(single_mask)
)

assert empty_loss is None

print("PASS: no supervised loss for all-masked batch.")

print("\n========== EXTREME LOGITS ==========")

extreme_logits = torch.tensor([[
    [1000.0, -1000.0],
    [-1000.0, 1000.0]
]], requires_grad=True)

extreme_targets = torch.tensor([[
    [0, 1],
    [1, 0]
]], dtype=torch.uint8)

extreme_mask = torch.ones(
    1, 2, 2,
    dtype=torch.bool
)

extreme_loss = criterion(
    extreme_logits,
    extreme_targets,
    extreme_mask
)

assert torch.isfinite(extreme_loss)

extreme_loss.backward()

assert torch.isfinite(
    extreme_logits.grad
).all()

print("PASS: numerically stable extreme-logit loss and gradients.")

print("\n========== SUPPLEMENTAL REFERENCE ==========")

supplemental_loss = MaskedBinaryCrossEntropy(
    positive_weights=(1.0, 1.0)
)

supplemental_logits = torch.zeros(
    1, 1, 2,
    dtype=torch.float64
)

supplemental_targets = torch.ones_like(
    supplemental_logits
)

supplemental_mask = torch.tensor([[
    [False, True]
]])

supplemental_result = supplemental_loss(
    supplemental_logits,
    supplemental_targets,
    supplemental_mask
)

assert math.isclose(
    supplemental_result.item(),
    math.log(2),
    rel_tol=1e-10
)

print("PASS: unweighted positive-only supplemental loss reference.")

print("\n========== FINAL SUMMARY ==========")
print("PASS: classification head implementation.")
print("PASS: 130 actual trainable parameters.")
print("PASS: independent logits.")
print("PASS: weighted masked BCE implementation.")
print("PASS: masked gradient exclusion.")
print("PASS: inactive-channel and all-masked batch handling.")
print("PASS: synthetic loss validation completed.")
