"""Temporal embedding differences and feature fusion."""

import torch
from torch import nn


def compute_temporal_differences(
    embeddings: torch.Tensor,
    input_mask: torch.Tensor,
    frame_indices: torch.Tensor
) -> torch.Tensor:
    """Compute absolute differences between adjacent real frames.

    Each batch row must represent a single video window.
    Global frame indices identify consecutive source frames.
    The input mask identifies real and virtual positions.
    """

    if embeddings.ndim != 3:
        raise ValueError("Expected BTC embedding tensor")

    batch_size, time_steps, features = embeddings.shape

    if batch_size == 0 or time_steps == 0 or features == 0:
        raise ValueError("Empty embedding dimension")

    if not embeddings.is_floating_point():
        raise TypeError("Expected floating-point embeddings")

    if tuple(input_mask.shape) != (batch_size, time_steps):
        raise ValueError("Input mask shape mismatch")

    if tuple(frame_indices.shape) != (batch_size, time_steps):
        raise ValueError("Frame indices shape mismatch")

    if input_mask.dtype != torch.bool:
        raise TypeError("Input mask must be boolean")

    if frame_indices.dtype != torch.int64:
        raise TypeError("Frame indices must use int64")

    if (
        embeddings.device != input_mask.device
        or embeddings.device != frame_indices.device
    ):
        raise ValueError("All inputs must share a device")

    safe_embeddings = embeddings.masked_fill(
        ~input_mask[..., None],
        0.0
    )

    adjacent = (
        input_mask[:, 1:]
        & input_mask[:, :-1]
        & (frame_indices[:, 1:] >= 0)
        & (frame_indices[:, :-1] >= 0)
        & (
            frame_indices[:, 1:]
            == frame_indices[:, :-1] + 1
        )
    )

    differences = torch.abs(
        safe_embeddings[:, 1:]
        - safe_embeddings[:, :-1]
    )

    differences = differences.masked_fill(
        ~adjacent[..., None],
        0.0
    )

    first_difference = torch.zeros_like(
        safe_embeddings[:, :1]
    )

    return torch.cat(
        (first_difference, differences),
        dim=1
    )


class TemporalFeatureFusion(nn.Module):
    """Combine visual embeddings and explicit temporal differences."""

    def __init__(
        self,
        embedding_dimension: int = 128,
        output_dimension: int = 64
    ):
        super().__init__()

        if embedding_dimension <= 0 or output_dimension <= 0:
            raise ValueError("Feature dimensions must be positive")

        self.embedding_dimension = embedding_dimension
        self.output_dimension = output_dimension

        self.projection = nn.Linear(
            embedding_dimension * 2,
            output_dimension,
            bias=False
        )

        self.normalization = nn.LayerNorm(
            output_dimension,
            eps=1e-5,
            elementwise_affine=True
        )

        self.activation = nn.ReLU6()

    def forward(
        self,
        embeddings: torch.Tensor,
        input_mask: torch.Tensor,
        frame_indices: torch.Tensor
    ) -> torch.Tensor:

        if embeddings.ndim != 3:
            raise ValueError("Expected BTC embedding tensor")

        if embeddings.shape[-1] != self.embedding_dimension:
            raise ValueError("Unexpected embedding dimension")

        differences = compute_temporal_differences(
            embeddings,
            input_mask,
            frame_indices
        )

        embeddings = embeddings.masked_fill(
            ~input_mask[..., None],
            0.0
        )

        combined = torch.cat(
            (embeddings, differences),
            dim=-1
        )

        features = self.projection(combined)
        features = self.normalization(features)
        features = self.activation(features)

        features = features.masked_fill(
            ~input_mask[..., None],
            0.0
        )

        return features
