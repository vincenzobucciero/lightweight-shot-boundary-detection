"""Smoke validation of the implemented spatial encoder."""

import json
from pathlib import Path

import torch
from torch import nn

from shot_detection.models.spatial_encoder import SpatialEncoder


torch.manual_seed(42)
torch.set_num_threads(1)

root = Path(__file__).resolve().parents[2]

config = json.loads(
    (root / "configs/model/spatial_encoder_v1.json").read_text()
)

encoder = SpatialEncoder()
encoder.eval()

print("========== PARAMETER VALIDATION ==========")

total_parameters = sum(
    p.numel()
    for p in encoder.parameters()
    if p.requires_grad
)

kernel_weights = sum(
    module.weight.numel()
    for module in encoder.modules()
    if isinstance(module, (nn.Conv2d, nn.Linear))
)

groupnorm_parameters = sum(
    p.numel()
    for module in encoder.modules()
    if isinstance(module, nn.GroupNorm)
    for p in module.parameters(recurse=False)
)

layernorm_parameters = sum(
    p.numel()
    for module in encoder.modules()
    if isinstance(module, nn.LayerNorm)
    for p in module.parameters(recurse=False)
)

expected = config["analytical_estimates"]

assert total_parameters == expected["trainable_parameters"]
assert kernel_weights == expected["kernel_weights"]
assert groupnorm_parameters == expected["group_norm_parameters"]
assert layernorm_parameters == expected["layer_norm_parameters"]

print("Kernel weights:", kernel_weights)
print("GroupNorm parameters:", groupnorm_parameters)
print("LayerNorm parameters:", layernorm_parameters)
print("Total trainable parameters:", total_parameters)

print("PASS: actual parameter count matches architecture design.")

print("\n========== SPATIAL STAGE SHAPES ==========")

expected_shapes = {
    "stem": (16, 18, 32),
    "block_1": (16, 18, 32),
    "block_2": (32, 9, 16),
    "block_3": (32, 9, 16),
    "block_4": (64, 5, 8),
    "block_5": (64, 5, 8),
    "pool": (64, 1, 1),
    "embedding": (128,)
}

observed_shapes = {}
mac_counts = []

def shape_hook(name):

    def hook(module, inputs, output):
        observed_shapes[name] = tuple(output.shape[1:])

    return hook


def mac_hook(module, inputs, output):

    macs = (
        output.numel()
        // output.shape[0]
        * module.weight[0].numel()
    )

    mac_counts.append(macs)


handles = [
    encoder.stem.register_forward_hook(shape_hook("stem")),
    encoder.pool.register_forward_hook(shape_hook("pool")),
    encoder.embedding.register_forward_hook(shape_hook("embedding"))
]

for index, block in enumerate(encoder.blocks, 1):

    handles.append(
        block.register_forward_hook(
            shape_hook("block_" + str(index))
        )
    )

for module in encoder.modules():

    if isinstance(module, (nn.Conv2d, nn.Linear)):

        handles.append(
            module.register_forward_hook(mac_hook)
        )

frames = torch.rand(2, 3, 3, 36, 64)

input_mask = torch.tensor([
    [True, True, True],
    [False, True, True]
])

with torch.no_grad():
    embeddings = encoder(frames, input_mask)

for handle in handles:
    handle.remove()

for name, expected_shape in expected_shapes.items():

    actual = observed_shapes[name]

    assert actual == expected_shape

    print(name, actual)

assert embeddings.shape == (2, 3, 128)

mac_per_frame = sum(mac_counts)

assert (
    mac_per_frame
    == expected["convolution_and_linear_mac_per_frame"]
)

print("Output embeddings:", tuple(embeddings.shape))
print("MAC derived from executed layer shapes:", mac_per_frame)

print("PASS: all spatial dimensions and analytical MAC counts.")

print("\n========== FRAME INDEPENDENCE ==========")

with torch.no_grad():

    isolated = encoder(
        frames[0:1, 1:2],
        input_mask[0:1, 1:2]
    )

    changed = frames.clone()
    changed[0, 0] = torch.rand_like(changed[0, 0])

    changed_embeddings = encoder(
        changed,
        input_mask
    )

torch.testing.assert_close(
    embeddings[0, 1],
    isolated[0, 0],
    atol=1e-5,
    rtol=1e-4
)

torch.testing.assert_close(
    embeddings[0, 1],
    changed_embeddings[0, 1],
    atol=1e-5,
    rtol=1e-4
)

print("PASS: frame embeddings are independent of neighboring frames.")

print("\n========== VIRTUAL FRAME MASKING ==========")

assert torch.count_nonzero(
    embeddings[~input_mask]
).item() == 0

invalid_frames = frames.clone()
invalid_frames[~input_mask] = float("nan")

with torch.no_grad():

    masked_embeddings = encoder(
        invalid_frames,
        input_mask
    )

assert torch.isfinite(masked_embeddings).all()

assert torch.count_nonzero(
    masked_embeddings[~input_mask]
).item() == 0

torch.testing.assert_close(
    embeddings[input_mask],
    masked_embeddings[input_mask]
)

print("PASS: virtual frame embeddings are zero.")
print("PASS: invalid virtual input values are isolated.")

print("\n========== GRADIENT SMOKE TEST ==========")

encoder.train()

gradient_frames = frames.clone().requires_grad_(True)

output = encoder(
    gradient_frames,
    input_mask
)

loss = output[input_mask][:, 0].square().mean()

loss.backward()

assert torch.isfinite(loss)

assert all(
    p.grad is not None
    and torch.isfinite(p.grad).all()
    for p in encoder.parameters()
)

assert any(
    torch.count_nonzero(p.grad).item() > 0
    for p in encoder.parameters()
)

assert gradient_frames.grad is not None

assert torch.count_nonzero(
    gradient_frames.grad[~input_mask]
).item() == 0

print("PASS: finite trainable parameter gradients.")
print("PASS: virtual positions do not receive input gradients.")

print("\n========== FINAL SUMMARY ==========")
print("PASS: spatial encoder implementation.")
print("PASS: 42672 actual trainable parameters.")
print("PASS: frame independence.")
print("PASS: virtual frame masking.")
print("PASS: forward and backward smoke validation.")
