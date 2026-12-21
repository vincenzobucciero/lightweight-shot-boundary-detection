"""Smoke validation of explicit temporal feature fusion."""

import torch

from shot_detection.models.temporal_fusion import (
    TemporalFeatureFusion,
    compute_temporal_differences
)


torch.manual_seed(42)
torch.set_num_threads(1)

fusion = TemporalFeatureFusion()
fusion.eval()

print("========== PARAMETER VALIDATION ==========")

total_parameters = sum(
    p.numel()
    for p in fusion.parameters()
    if p.requires_grad
)

projection_weights = fusion.projection.weight.numel()

normalization_parameters = sum(
    p.numel()
    for p in fusion.normalization.parameters()
)

assert projection_weights == 16384
assert normalization_parameters == 128
assert total_parameters == 16512

print("Projection weights:", projection_weights)
print("Normalization parameters:", normalization_parameters)
print("Total trainable parameters:", total_parameters)

print("PASS: actual parameter count matches architecture design.")

print("\n========== TEMPORAL DIFFERENCE REFERENCE ==========")

embeddings = torch.tensor([[
    [float("nan"), float("nan")],
    [1.0, 2.0],
    [4.0, 6.0],
    [4.0, 8.0],
    [float("nan"), float("nan")]
]])

input_mask = torch.tensor([[
    False, True, True, True, False
]])

frame_indices = torch.tensor([[
    -1, 0, 1, 2, -1
]])

expected = torch.tensor([[
    [0.0, 0.0],
    [0.0, 0.0],
    [3.0, 4.0],
    [0.0, 2.0],
    [0.0, 0.0]
]])

differences = compute_temporal_differences(
    embeddings,
    input_mask,
    frame_indices
)

torch.testing.assert_close(differences, expected)

print("Frame indices:", frame_indices.tolist())
print("Differences:", differences.tolist())

print("PASS: first-frame and virtual differences.")

print("\n========== NONCONSECUTIVE FRAME INDICES ==========")

gap_embeddings = torch.tensor([[
    [1.0, 2.0],
    [2.0, 4.0],
    [8.0, 7.0],
    [9.0, 9.0]
]])

gap_mask = torch.ones(
    1, 4,
    dtype=torch.bool
)

gap_indices = torch.tensor([[
    7, 8, 11, 12
]])

gap_differences = compute_temporal_differences(
    gap_embeddings,
    gap_mask,
    gap_indices
)

torch.testing.assert_close(
    gap_differences,
    torch.tensor([[
        [0.0, 0.0],
        [1.0, 2.0],
        [0.0, 0.0],
        [1.0, 2.0]
    ]])
)

print("PASS: nonconsecutive positions do not produce differences.")

print("\n========== FEATURE FUSION SHAPES ==========")

features = torch.randn(2, 256, 128)

mask = torch.ones(
    2, 256,
    dtype=torch.bool
)

mask[1, :63] = False

indices = torch.arange(256).repeat(2, 1)

indices[1] -= 63
indices[1, :63] = -1

with torch.no_grad():

    output = fusion(
        features,
        mask,
        indices
    )

assert output.shape == (2, 256, 64)
assert torch.isfinite(output).all()

assert torch.count_nonzero(
    output[~mask]
).item() == 0

invalid_features = features.clone()
invalid_features[~mask] = float("nan")

with torch.no_grad():

    masked_output = fusion(
        invalid_features,
        mask,
        indices
    )

assert torch.isfinite(masked_output).all()

torch.testing.assert_close(
    output,
    masked_output
)

print("Input shape:", tuple(features.shape))
print("Output shape:", tuple(output.shape))
print("MAC per projection:", projection_weights)

print("PASS: temporal feature fusion shapes.")
print("PASS: virtual positions remain zero.")

print("\n========== INTERNAL WINDOW CONSISTENCY ==========")

full_embeddings = torch.randn(2, 400, 128)

full_mask = torch.ones(
    2, 400,
    dtype=torch.bool
)

full_indices = torch.arange(400).repeat(2, 1)

with torch.no_grad():

    full_output = fusion(
        full_embeddings,
        full_mask,
        full_indices
    )

    chunk_output = fusion(
        full_embeddings[:, 70:326],
        full_mask[:, 70:326],
        full_indices[:, 70:326]
    )

torch.testing.assert_close(
    full_output[:, 71:326],
    chunk_output[:, 1:],
    atol=1e-5,
    rtol=1e-4
)

print("PASS: internal window features match full-sequence features.")
print("PASS: only the local leftmost position lacks its predecessor.")

print("\n========== SINGLE FRAME ==========")

with torch.no_grad():

    single_output = fusion(
        full_embeddings[:, :1],
        full_mask[:, :1],
        full_indices[:, :1]
    )

assert single_output.shape == (2, 1, 64)

print("PASS: one-frame input supported.")

print("\n========== GRADIENT SMOKE TEST ==========")

fusion.train()

gradient_embeddings = features.clone().requires_grad_(True)

gradient_output = fusion(
    gradient_embeddings,
    mask,
    indices
)

loss = gradient_output[mask].square().mean()

loss.backward()

assert torch.isfinite(loss)

assert all(
    p.grad is not None
    and torch.isfinite(p.grad).all()
    for p in fusion.parameters()
)

assert any(
    torch.count_nonzero(p.grad).item() > 0
    for p in fusion.parameters()
)

assert gradient_embeddings.grad is not None
assert torch.isfinite(gradient_embeddings.grad).all()

assert torch.count_nonzero(
    gradient_embeddings.grad[~mask]
).item() == 0

print("PASS: finite trainable parameter gradients.")
print("PASS: virtual positions do not receive gradients.")

print("\n========== FINAL SUMMARY ==========")
print("PASS: temporal feature fusion implementation.")
print("PASS: 16512 actual trainable parameters.")
print("PASS: explicit temporal difference computation.")
print("PASS: internal window consistency.")
print("PASS: forward and backward smoke validation.")
