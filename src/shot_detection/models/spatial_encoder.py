"""Shared lightweight spatial encoder for video frames."""

import torch
from torch import nn


class InvertedResidualBlock(nn.Module):
    """Spatial inverted residual block with depthwise convolution."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        expansion: int = 2,
        stride: int = 1,
        groups: int = 8,
        epsilon: float = 1e-5
    ):
        super().__init__()

        if stride not in (1, 2):
            raise ValueError("Stride must be 1 or 2")

        expanded_channels = input_channels * expansion

        self.use_residual = (
            stride == 1
            and input_channels == output_channels
        )

        self.expand = nn.Sequential(
            nn.Conv2d(
                input_channels,
                expanded_channels,
                kernel_size=1,
                bias=False
            ),
            nn.GroupNorm(
                groups,
                expanded_channels,
                eps=epsilon
            ),
            nn.ReLU6()
        )

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                expanded_channels,
                expanded_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=expanded_channels,
                bias=False
            ),
            nn.GroupNorm(
                groups,
                expanded_channels,
                eps=epsilon
            ),
            nn.ReLU6()
        )

        self.project = nn.Sequential(
            nn.Conv2d(
                expanded_channels,
                output_channels,
                kernel_size=1,
                bias=False
            ),
            nn.GroupNorm(
                groups,
                output_channels,
                eps=epsilon
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out = self.expand(x)
        out = self.depthwise(out)
        out = self.project(out)

        if self.use_residual:
            out = x + out

        return out


class SpatialEncoder(nn.Module):
    """Encode RGB frames independently into 128-dimensional embeddings."""

    def __init__(self):
        super().__init__()

        self.input_channels = 3
        self.input_height = 36
        self.input_width = 64
        self.embedding_dimension = 128

        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                16,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(
                8,
                16,
                eps=1e-5
            ),
            nn.ReLU6()
        )

        self.blocks = nn.Sequential(
            InvertedResidualBlock(16, 16, expansion=2, stride=1),
            InvertedResidualBlock(16, 32, expansion=2, stride=2),
            InvertedResidualBlock(32, 32, expansion=2, stride=1),
            InvertedResidualBlock(32, 64, expansion=2, stride=2),
            InvertedResidualBlock(64, 64, expansion=2, stride=1)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.embedding = nn.Sequential(
            nn.Linear(
                64,
                self.embedding_dimension,
                bias=False
            ),
            nn.LayerNorm(
                self.embedding_dimension,
                eps=1e-5,
                elementwise_affine=True
            )
        )

    def encode_frames(
        self,
        frames: torch.Tensor
    ) -> torch.Tensor:
        """Encode a batch of normalized RGB frames in NCHW layout."""

        if frames.ndim != 4:
            raise ValueError("Expected NCHW frame tensor")

        expected_shape = (
            self.input_channels,
            self.input_height,
            self.input_width
        )

        if tuple(frames.shape[1:]) != expected_shape:
            raise ValueError(
                "Unexpected spatial input dimensions"
            )

        if frames.shape[0] == 0:
            raise ValueError("Empty frame batch")

        if not frames.is_floating_point():
            raise TypeError("Expected normalized floating-point frames")

        x = self.stem(frames)
        x = self.blocks(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.embedding(x)

        return x

    def forward(
        self,
        frames: torch.Tensor,
        input_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode BTCHW windows and zero virtual frame embeddings."""

        if frames.ndim != 5:
            raise ValueError("Expected BTCHW video tensor")

        batch_size, time_steps, channels, height, width = frames.shape

        if batch_size == 0 or time_steps == 0:
            raise ValueError("Empty batch or temporal dimension")

        if tuple(input_mask.shape) != (batch_size, time_steps):
            raise ValueError("Input mask shape mismatch")

        if input_mask.dtype != torch.bool:
            raise TypeError("Input mask must be boolean")

        if frames.device != input_mask.device:
            raise ValueError("Frames and input mask must share a device")

        if not frames.is_floating_point():
            raise TypeError("Expected normalized floating-point frames")

        # Virtual temporal positions must not influence the encoder.
        # This also prevents invalid virtual values from propagating.
        frames = frames.masked_fill(
            ~input_mask[..., None, None, None],
            0.0
        )

        flat_frames = frames.reshape(
            batch_size * time_steps,
            channels,
            height,
            width
        )

        embeddings = self.encode_frames(flat_frames)

        embeddings = embeddings.reshape(
            batch_size,
            time_steps,
            self.embedding_dimension
        )

        embeddings = embeddings.masked_fill(
            ~input_mask[..., None],
            0.0
        )

        return embeddings
