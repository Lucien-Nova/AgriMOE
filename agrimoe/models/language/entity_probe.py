"""Small frozen-feature probes for long-tailed crop and disease recognition."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class EntityProbe(nn.Module):
    """Linear or residual-MLP classifier over one frozen visual representation."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("entity probe dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.input_norm = nn.LayerNorm(input_dim)
        if hidden_dim is None:
            self.classifier = nn.Linear(input_dim, output_dim)
        else:
            if hidden_dim <= 0:
                raise ValueError("hidden dimension must be positive")
            self.classifier = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError("entity probe features must have shape [B, D]")
        return self.classifier(self.input_norm(features))


def effective_number_class_weights(
    class_counts: torch.Tensor,
    *,
    beta: float = 0.999,
) -> torch.Tensor:
    """Return normalized effective-number weights while keeping absent classes at zero."""

    if class_counts.ndim != 1 or (class_counts < 0).any():
        raise ValueError("class counts must be a non-negative vector")
    if not 0 < beta < 1:
        raise ValueError("beta must be in (0, 1)")
    counts = class_counts.float()
    present = counts > 0
    weights = counts.new_zeros(counts.shape)
    weights[present] = (1.0 - beta) / (1.0 - beta ** counts[present])
    weights[present] /= weights[present].mean()
    return weights


def logit_adjustment(class_counts: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Return Train-prior logit offsets; absent classes remain effectively disabled."""

    if class_counts.ndim != 1 or (class_counts < 0).any() or tau < 0:
        raise ValueError("invalid class counts or logit-adjustment temperature")
    probabilities = class_counts.float() / class_counts.sum().clamp_min(1.0)
    return tau * probabilities.clamp_min(1e-12).log()


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_weights: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Compute class-balanced focal cross entropy for one entity category."""

    if gamma < 0:
        raise ValueError("focal gamma must be non-negative")
    cross_entropy = F.cross_entropy(
        logits.float(), targets, weight=class_weights, reduction="none"
    )
    probability = torch.exp(-cross_entropy)
    return (((1.0 - probability) ** gamma) * cross_entropy).mean()


__all__ = [
    "EntityProbe",
    "effective_number_class_weights",
    "focal_cross_entropy",
    "logit_adjustment",
]
