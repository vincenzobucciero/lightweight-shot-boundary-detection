"""Masked independent binary classification losses."""

import math

import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_POSITIVE_WEIGHTS = (
    math.sqrt(20998749 / 104250),
    math.sqrt(20736584 / 366415)
)


class MaskedBinaryCrossEntropy(nn.Module):
    """Independent masked BCE with an active-channel mean reduction.

    Returns None when no supervised positions are available.
    The training loop must skip the optimizer update in that case.
    """

    def __init__(
        self,
        positive_weights=DEFAULT_POSITIVE_WEIGHTS
    ):
        super().__init__()

        if len(positive_weights) != 2:
            raise ValueError("Expected two positive class weights")

        if any(
            not math.isfinite(float(w)) or float(w) <= 0
            for w in positive_weights
        ):
            raise ValueError("Positive weights must be finite and positive")

        self.register_buffer(
            "positive_weights",
            torch.tensor(
                positive_weights,
                dtype=torch.float64
            )
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        supervision_mask: torch.Tensor
    ):

        if logits.ndim != 3 or logits.shape[-1] != 2:
            raise ValueError("Expected BTC logits with two channels")

        if logits.shape != targets.shape:
            raise ValueError("Logits and targets shape mismatch")

        if logits.shape != supervision_mask.shape:
            raise ValueError("Logits and mask shape mismatch")

        if supervision_mask.dtype != torch.bool:
            raise TypeError("Supervision mask must be boolean")

        if not logits.is_floating_point():
            raise TypeError("Expected floating-point logits")

        if (
            logits.device != targets.device
            or logits.device != supervision_mask.device
        ):
            raise ValueError("Loss inputs must share a device")

        active_losses = []

        for channel in range(2):

            valid = supervision_mask[..., channel]

            # Select supervised positions before evaluating BCE.
            # Masked NaN values must not enter the loss computation.
            selected_logits = logits[..., channel][valid]
            selected_targets = targets[..., channel][valid]

            if selected_logits.numel() == 0:
                continue

            if not torch.all(
                (selected_targets == 0)
                | (selected_targets == 1)
            ):
                raise ValueError("Nonbinary supervised target")

            selected_targets = selected_targets.to(
                dtype=selected_logits.dtype
            )

            weight = self.positive_weights[channel].to(
                device=selected_logits.device,
                dtype=selected_logits.dtype
            )

            channel_loss = F.binary_cross_entropy_with_logits(
                selected_logits,
                selected_targets,
                pos_weight=weight,
                reduction="mean"
            )

            active_losses.append(channel_loss)

        if not active_losses:
            return None

        return torch.stack(active_losses).mean()
