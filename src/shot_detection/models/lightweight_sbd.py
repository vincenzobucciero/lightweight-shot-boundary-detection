"""Complete lightweight spatiotemporal shot boundary detector."""

import torch
from torch import nn

from shot_detection.models.spatial_encoder import SpatialEncoder

from shot_detection.models.temporal_fusion import TemporalFeatureFusion

from shot_detection.models.temporal_tcn import (
    TemporalConvolutionalNetwork
)

from shot_detection.models.classification_head import ClassificationHead


class LightweightSBD(nn.Module):
    """Lightweight offline shot boundary detection model."""

    def __init__(
        self,
        *,
        embedding_dimension=128,
        temporal_channels=64,
        dilations=(1, 2, 4, 8, 16)
    ):
        super().__init__()

        if (
            embedding_dimension != 128
            or temporal_channels != 64
            or tuple(dilations) != (1, 2, 4, 8, 16)
        ):
            raise ValueError(
                "Unsupported architecture configuration for Lightweight SBD v1"
            )

        self.spatial_encoder = SpatialEncoder()

        self.temporal_fusion = TemporalFeatureFusion(
            embedding_dimension=embedding_dimension,
            output_dimension=temporal_channels
        )

        self.temporal_network = TemporalConvolutionalNetwork(
            channels=temporal_channels,
            dilations=tuple(dilations)
        )

        self.classification_head = ClassificationHead(
            input_dimension=temporal_channels
        )

    @property
    def feature_receptive_field(self) -> int:

        return self.temporal_network.feature_receptive_field

    @property
    def raw_frame_receptive_field(self) -> int:

        return self.feature_receptive_field + 1

    def forward(
        self,
        frames: torch.Tensor,
        input_mask: torch.Tensor,
        frame_indices: torch.Tensor
    ) -> torch.Tensor:
        """Return independent hard-cut and gradual-transition logits.

        Frames:
            BTCHW RGB input. uint8 values are normalized internally.
            Float32 inputs must already be normalized to [0, 1].

        Input mask:
            Boolean BT tensor identifying real temporal positions.

        Frame indices:
            Int64 BT tensor with global frame indices.
            Virtual positions must have index -1.

        Returns:
            BTC tensor containing two independent logits per position.
            Only real positions may be consumed during inference.
            Training supervision is controlled by a separate loss mask.
        """

        if frames.ndim != 5:
            raise ValueError("Expected BTCHW video tensor")

        batch_size, time_steps, channels, height, width = frames.shape

        if batch_size == 0 or time_steps == 0:
            raise ValueError("Empty batch or temporal dimension")

        if (channels, height, width) != (3, 36, 64):
            raise ValueError("Unexpected RGB frame dimensions")

        if tuple(input_mask.shape) != (batch_size, time_steps):
            raise ValueError("Input mask shape mismatch")

        if tuple(frame_indices.shape) != (batch_size, time_steps):
            raise ValueError("Frame indices shape mismatch")

        if input_mask.dtype != torch.bool:
            raise TypeError("Input mask must be boolean")

        if frame_indices.dtype != torch.int64:
            raise TypeError("Frame indices must use int64")

        if (
            frames.device != input_mask.device
            or frames.device != frame_indices.device
        ):
            raise ValueError("Model inputs must share a device")

        valid_index_policy = torch.where(
            input_mask,
            frame_indices >= 0,
            frame_indices == -1
        )

        if not torch.all(valid_index_policy):
            raise ValueError("Input mask and frame indices are inconsistent")

        # Input normalization.
        if frames.dtype == torch.uint8:

            frames = frames.to(torch.float32).div(255.0)

        elif frames.dtype != torch.float32:

            raise TypeError(
                "Expected uint8 RGB or normalized float32 input"
            )

        # Shared frame-wise spatial encoding.
        embeddings = self.spatial_encoder(
            frames,
            input_mask
        )

        # Explicit temporal differences and feature fusion.
        temporal_features = self.temporal_fusion(
            embeddings,
            input_mask,
            frame_indices
        )

        # Noncausal temporal convolutional network.
        temporal_features = self.temporal_network(
            temporal_features,
            input_mask
        )

        # Two independent classification logits.
        logits = self.classification_head(
            temporal_features
        )

        return logits
