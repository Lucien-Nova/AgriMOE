"""Linear classification head for frozen visual representations."""

from __future__ import annotations

import torch
from torch import nn


class LinearProbeHead(nn.Module):
    """Apply one affine projection to pooled backbone features."""

    def __init__(self, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be greater than one, got {num_classes}")
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2:
            raise ValueError(f"features must have shape [B, D], got {tuple(features.shape)}")
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected feature dimension {self.feature_dim}, got {features.shape[-1]}"
            )
        return self.classifier(features)

