"""Smoke validation of the implemented temporal network."""

import torch
from torch import nn

from shot_detection.data.temporal import (
    WindowSpec,
    iter_windows
)

from shot_detection.models.temporal_tcn import (
    TemporalConvolutionalNetwork
)


torch.manual_seed(42)
torch.set_num_threads(1)

tcn = TemporalConvolutionalNetwork()
tcn.eval()

print("========== PARAMETER VALIDATION ==========")

convolution_weights = sum(
    module.weight.numel()
    for module in tcn.modules()
    if isinstance(module, nn.Conv1d)
)

normalization_parameters = sum(
    p.numel()
    for module in tcn.modules()
    if isinstance(module, nn.LayerNorm)
    for p in module.parameters(recurse=False)
)

total_parameters = sum(
    p.numel()
    for p in tcn.parameters()
    if p.requires_grad
)

assert convolution_weights == 122880
assert normalization_parameters == 1280
assert total_parameters == 124160

print("Convolution weights:", convolution_weights)
print("LayerNorm parameters:", normalization_parameters)
print("Total trainable parameters:", total_parameters)

print("\n========== RESIDUAL BLOCKS ==========")

for index, block in enumerate(tcn.blocks, 1):

    parameters = sum(
        p.numel()
        for p in block.parameters()
    )

    assert parameters == 24832

    print(
        "Block {}: dilation={} | parameters={}".format(
            index,
            block.dilation,
            parameters
        )
    )

print("PASS: actual parameter count matches architecture design.")

print("\n========== RECEPTIVE FIELD ==========")

receptive_field = 1

for index, block in enumerate(tcn.blocks, 1):

    for conv in (block.conv1, block.conv2):

        assert conv.stride == (1,)

        receptive_field += (
            conv.kernel_size[0] - 1
        ) * conv.dilation[0]

    print(
        "Block {}: receptive field={}".format(
            index,
            receptive_field
        )
    )

assert receptive_field == 125
assert tcn.feature_receptive_field == 125

raw_receptive_field = receptive_field + 1

assert raw_receptive_field == 126

print("Feature receptive field:", receptive_field)
print("Combined raw-frame receptive field:", raw_receptive_field)

print("PASS: implemented dilation schedule.")

print("\n========== TEMPORAL OUTPUT SHAPES ==========")

features = torch.randn(2, 256, 64)

mask = torch.ones(
    2, 256,
    dtype=torch.bool
)

mask[1, :63] = False
mask[1, -62:] = False

with torch.no_grad():

    output = tcn(
        features,
        mask
    )

assert output.shape == (2, 256, 64)
assert torch.isfinite(output).all()

assert torch.count_nonzero(
    output[~mask]
).item() == 0

invalid_features = features.clone()
invalid_features[~mask] = float("nan")

with torch.no_grad():

    masked_output = tcn(
        invalid_features,
        mask
    )

torch.testing.assert_close(
    output,
    masked_output
)

print("Input shape:", tuple(features.shape))
print("Output shape:", tuple(output.shape))
print("PASS: output dimensions and virtual-position masking.")

print("\n========== FULL / CHUNKED TCN EQUIVALENCE ==========")

spec = WindowSpec()

for frame_count in (1, 131, 132, 263):

    full_features = torch.randn(
        1, frame_count, 64
    )

    full_mask = torch.ones(
        1, frame_count,
        dtype=torch.bool
    )

    with torch.no_grad():

        full_output = tcn(
            full_features,
            full_mask
        )

        chunks = []
        covered_indices = []

        for window in iter_windows(
            frame_count,
            spec
        ):

            indices = torch.from_numpy(
                window.frame_indices()
            )

            valid = indices >= 0

            chunk_features = full_features[
                :, indices.clamp_min(0)
            ].clone()

            chunk_features[:, ~valid] = float("nan")

            chunk_output = tcn(
                chunk_features,
                valid.unsqueeze(0)
            )

            start = window.local_core_start
            end = window.local_core_end

            chunks.append(
                chunk_output[:, start:end]
            )

            covered_indices.extend(
                indices[start:end].tolist()
            )

        stitched = torch.cat(
            chunks,
            dim=1
        )

    assert covered_indices == list(range(frame_count))

    assert stitched.shape == full_output.shape

    torch.testing.assert_close(
        stitched,
        full_output,
        atol=1e-5,
        rtol=1e-4
    )

    max_error = (
        stitched - full_output
    ).abs().max().item()

    print(
        "Frames: {} | Windows: {} | Max error: {:.3e} | PASS".format(
            frame_count,
            len(chunks),
            max_error
        )
    )

print("PASS: actual PyTorch TCN full/chunked equivalence.")

print("\n========== GRADIENT SMOKE TEST ==========")

tcn.train()

gradient_features = torch.randn(
    2, 64, 64,
    requires_grad=True
)

gradient_mask = torch.ones(
    2, 64,
    dtype=torch.bool
)

gradient_mask[1, :8] = False
gradient_mask[1, -8:] = False

gradient_output = tcn(
    gradient_features,
    gradient_mask
)

loss = gradient_output[gradient_mask].square().mean()

loss.backward()

assert torch.isfinite(loss)

assert all(
    p.grad is not None
    and torch.isfinite(p.grad).all()
    for p in tcn.parameters()
)

assert any(
    torch.count_nonzero(p.grad).item() > 0
    for p in tcn.parameters()
)

assert gradient_features.grad is not None

assert torch.isfinite(gradient_features.grad).all()

assert torch.count_nonzero(
    gradient_features.grad[~gradient_mask]
).item() == 0

print("PASS: finite trainable parameter gradients.")
print("PASS: virtual positions do not receive gradients.")

print("\n========== FINAL SUMMARY ==========")
print("PASS: temporal convolutional network implementation.")
print("PASS: 124160 actual trainable parameters.")
print("PASS: receptive field matches architecture design.")
print("PASS: intermediate masking and chunked equivalence.")
print("PASS: forward and backward smoke validation.")
