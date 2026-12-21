"""Smoke validation of the integrated Lightweight SBD model."""

import torch

from shot_detection.models.lightweight_sbd import LightweightSBD

from shot_detection.training.losses import MaskedBinaryCrossEntropy


torch.manual_seed(42)
torch.set_num_threads(1)

model = LightweightSBD()
model.eval()

print("========== MODEL PARAMETER INVENTORY ==========")

components = {
    "spatial_encoder": model.spatial_encoder,
    "temporal_fusion": model.temporal_fusion,
    "temporal_network": model.temporal_network,
    "classification_head": model.classification_head
}

expected_parameters = {
    "spatial_encoder": 42672,
    "temporal_fusion": 16512,
    "temporal_network": 124160,
    "classification_head": 130
}

for name, component in components.items():

    parameters = sum(
        p.numel()
        for p in component.parameters()
        if p.requires_grad
    )

    assert parameters == expected_parameters[name]

    print(name, parameters)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

assert total_parameters == 183474

print("Total trainable parameters:", total_parameters)

print("Feature receptive field:", model.feature_receptive_field)
print("Raw-frame receptive field:", model.raw_frame_receptive_field)

assert model.feature_receptive_field == 125
assert model.raw_frame_receptive_field == 126

print("PASS: complete model matches analytical architecture.")

print("\n========== FULL MODEL FORWARD PASS ==========")

frames = torch.randint(
    0,
    256,
    (2, 8, 3, 36, 64),
    dtype=torch.uint8
)

input_mask = torch.tensor([
    [True, True, True, True, True, True, True, True],
    [False, False, True, True, True, True, True, False]
])

frame_indices = torch.tensor([
    [0, 1, 2, 3, 4, 5, 6, 7],
    [-1, -1, 0, 1, 2, 3, 4, -1]
], dtype=torch.int64)

with torch.no_grad():

    logits = model(
        frames,
        input_mask,
        frame_indices
    )

assert logits.shape == (2, 8, 2)
assert torch.isfinite(logits).all()

print("Input shape:", tuple(frames.shape))
print("Output shape:", tuple(logits.shape))

print("PASS: integrated uint8 forward pass.")

print("\n========== NORMALIZATION CONSISTENCY ==========")

normalized = frames.to(
    torch.float32
).div(255.0)

with torch.no_grad():

    float_logits = model(
        normalized,
        input_mask,
        frame_indices
    )

torch.testing.assert_close(
    logits,
    float_logits,
    atol=0,
    rtol=0
)

print("PASS: uint8 and normalized float32 inputs agree.")

print("\n========== VIRTUAL INPUT ISOLATION ==========")

invalid_frames = normalized.clone()

invalid_frames[~input_mask] = float("nan")

with torch.no_grad():

    masked_logits = model(
        invalid_frames,
        input_mask,
        frame_indices
    )

assert torch.isfinite(masked_logits).all()

torch.testing.assert_close(
    logits[input_mask],
    masked_logits[input_mask],
    atol=0,
    rtol=0
)

print("PASS: virtual input values do not affect real-frame logits.")

print("\n========== MASK AND INDEX CONSISTENCY ==========")

inconsistent_indices = frame_indices.clone()

inconsistent_indices[1, 0] = 100

try:

    model(
        frames,
        input_mask,
        inconsistent_indices
    )

except ValueError:

    print("PASS: inconsistent virtual indices rejected.")

else:

    raise AssertionError(
        "Inconsistent frame indices were accepted"
    )

print("\n========== END-TO-END BACKWARD PASS ==========")

model.train()

criterion = MaskedBinaryCrossEntropy()

gradient_frames = normalized.clone().requires_grad_(True)

training_logits = model(
    gradient_frames,
    input_mask,
    frame_indices
)

targets = torch.zeros(
    training_logits.shape,
    dtype=torch.uint8
)

targets[0, 2, 0] = 1
targets[0, 4:7, 1] = 1
targets[1, 4, 0] = 1

supervision_mask = (
    input_mask
    & (frame_indices > 0)
)[..., None].expand_as(targets).clone()

loss = criterion(
    training_logits,
    targets,
    supervision_mask
)

assert loss is not None
assert torch.isfinite(loss)

loss.backward()

for name, component in components.items():

    component_parameters = list(
        component.parameters()
    )

    assert all(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        for p in component_parameters
    )

    assert any(
        torch.count_nonzero(p.grad).item() > 0
        for p in component_parameters
    )

    print("PASS: finite gradients through", name)

assert gradient_frames.grad is not None
assert torch.isfinite(gradient_frames.grad).all()

assert torch.count_nonzero(
    gradient_frames.grad[~input_mask]
).item() == 0

print("Synthetic loss:", loss.item())

print("PASS: virtual frames do not receive input gradients.")

print("\n========== FINAL SUMMARY ==========")
print("PASS: complete Lightweight SBD model integration.")
print("PASS: 183474 actual trainable parameters.")
print("PASS: input normalization.")
print("PASS: virtual input isolation.")
print("PASS: end-to-end forward and backward validation.")
