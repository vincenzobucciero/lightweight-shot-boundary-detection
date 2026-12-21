"""Noncausal residual temporal convolutional network."""

import torch
from torch import nn


class TemporalResidualBlock(nn.Module):
    """Residual temporal block with intermediate virtual-position masking."""

    def __init__(
        self,
        channels: int = 64,
        dilation: int = 1,
        epsilon: float = 1e-5
    ):
        super().__init__()

        if channels <= 0 or dilation <= 0:
            raise ValueError("Channels and dilation must be positive")

        self.channels = channels
        self.dilation = dilation

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False
        )

        self.norm1 = nn.LayerNorm(
            channels,
            eps=epsilon,
            elementwise_affine=True
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False
        )

        self.norm2 = nn.LayerNorm(
            channels,
            eps=epsilon,
            elementwise_affine=True
        )

        self.activation = nn.ReLU6()

    def forward(
        self,
        x: torch.Tensor,
        input_mask: torch.Tensor
    ) -> torch.Tensor:

        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError("Unexpected temporal feature shape")

        if tuple(input_mask.shape) != tuple(x.shape[:2]):
            raise ValueError("Input mask shape mismatch")

        if input_mask.dtype != torch.bool:
            raise TypeError("Input mask must be boolean")

        if x.device != input_mask.device:
            raise ValueError("Features and mask must share a device")

        virtual = ~input_mask[..., None]

        x = x.masked_fill(virtual, 0.0)

        # First temporal convolution.
        # Conv1d expects BCT; external representations remain BTC.
        out = self.conv1(
            x.transpose(1, 2)
        ).transpose(1, 2)

        out = self.norm1(out)
        out = self.activation(out)

        # Prevent intermediate virtual activations from reaching conv2.
        out = out.masked_fill(virtual, 0.0)

        # Second temporal convolution.
        out = self.conv2(
            out.transpose(1, 2)
        ).transpose(1, 2)

        out = self.norm2(out)
        out = out.masked_fill(virtual, 0.0)

        # Residual connection.
        out = self.activation(x + out)

        # Preserve the virtual-position invariant across blocks.
        out = out.masked_fill(virtual, 0.0)

        return out


class TemporalConvolutionalNetwork(nn.Module):
    """Five-block noncausal temporal convolutional network."""

    def __init__(
        self,
        channels: int = 64,
        dilations=(1, 2, 4, 8, 16)
    ):
        super().__init__()

        if channels <= 0:
            raise ValueError("Channels must be positive")

        if not dilations or any(d <= 0 for d in dilations):
            raise ValueError("Invalid dilation sequence")

        self.channels = channels
        self.dilations = tuple(dilations)

        self.blocks = nn.ModuleList([
            TemporalResidualBlock(
                channels=channels,
                dilation=dilation
            )
            for dilation in self.dilations
        ])

    @property
    def feature_receptive_field(self) -> int:

        return 1 + 4 * sum(self.dilations)

    def forward(
        self,
        features: torch.Tensor,
        input_mask: torch.Tensor
    ) -> torch.Tensor:

        if features.ndim != 3:
            raise ValueError("Expected BTC temporal tensor")

        if features.shape[-1] != self.channels:
            raise ValueError("Unexpected temporal feature dimension")

        if features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("Empty batch or temporal dimension")

        if not features.is_floating_point():
            raise TypeError("Expected floating-point features")

        if tuple(input_mask.shape) != tuple(features.shape[:2]):
            raise ValueError("Input mask shape mismatch")

        if input_mask.dtype != torch.bool:
            raise TypeError("Input mask must be boolean")

        if features.device != input_mask.device:
            raise ValueError("Features and mask must share a device")

        x = features.masked_fill(
            ~input_mask[..., None],
            0.0
        )

        for block in self.blocks:

            x = block(x, input_mask)

        return x
