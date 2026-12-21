"""Independent hard-cut and gradual-transition classification logits."""

import torch
from torch import nn


class ClassificationHead(nn.Module):
    """Project temporal features to two independent logits."""

    def __init__(self, input_dimension: int = 64):
        super().__init__()

        if input_dimension <= 0:
            raise ValueError("Input dimension must be positive")

        self.input_dimension = input_dimension
        self.output_dimension = 2

        self.projection = nn.Linear(
            input_dimension,
            self.output_dimension,
            bias=True
        )

    def forward(
        self,
        features: torch.Tensor
    ) -> torch.Tensor:

        if features.ndim != 3:
            raise ValueError("Expected BTC feature tensor")

        if features.shape[-1] != self.input_dimension:
            raise ValueError("Unexpected feature dimension")

        if features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError("Empty batch or temporal dimension")

        if not features.is_floating_point():
            raise TypeError("Expected floating-point features")

        return self.projection(features)
