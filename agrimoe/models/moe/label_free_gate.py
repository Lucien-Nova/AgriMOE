"""Trainable confidence gates for label-free predicted entity routing."""

from __future__ import annotations

import torch
from torch import nn


class LabelFreePosteriorGate(nn.Module):
    """Produce two non-negative, initially zero gates for crop and disease posteriors."""

    def __init__(
        self,
        *,
        crop_classes: int,
        disease_classes: int,
        num_tasks: int,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        if min(crop_classes, disease_classes, num_tasks, hidden_dim) <= 0:
            raise ValueError("posterior gate dimensions must be positive")
        self.crop_classes = int(crop_classes)
        self.disease_classes = int(disease_classes)
        self.num_tasks = int(num_tasks)
        self.network = nn.Sequential(
            nn.LayerNorm(4 + self.num_tasks),
            nn.Linear(4 + self.num_tasks, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        # A zero output is an exact Q0-R0 fallback. The final layer remains trainable
        # because the straight-through positive part has an identity backward pass.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    @staticmethod
    def _entropy(posterior: torch.Tensor) -> torch.Tensor:
        normalized = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return -(normalized.clamp_min(1e-8) * normalized.clamp_min(1e-8).log()).sum(dim=-1)

    def forward(
        self,
        crop_posterior: torch.Tensor,
        disease_posterior: torch.Tensor,
        task_ids: torch.Tensor,
        task_mask: torch.Tensor,
    ) -> torch.Tensor:
        if crop_posterior.ndim != 2 or crop_posterior.shape[1] != self.crop_classes:
            raise ValueError("crop posterior has an unexpected shape")
        if disease_posterior.ndim != 2 or disease_posterior.shape[1] != self.disease_classes:
            raise ValueError("disease posterior has an unexpected shape")
        if task_ids.shape != task_mask.shape or task_ids.shape != (len(crop_posterior),):
            raise ValueError("task metadata must have shape [B]")
        features = torch.stack(
            (
                crop_posterior.max(dim=-1).values,
                disease_posterior.max(dim=-1).values,
                self._entropy(crop_posterior),
                self._entropy(disease_posterior),
            ),
            dim=-1,
        )
        task_features = torch.zeros(
            len(task_ids), self.num_tasks, dtype=features.dtype, device=features.device
        )
        valid = task_mask & (task_ids >= 0) & (task_ids < self.num_tasks)
        if valid.any():
            task_features[valid] = torch.nn.functional.one_hot(
                task_ids[valid], num_classes=self.num_tasks
            ).to(features.dtype)
        raw = self.network(torch.cat((features, task_features), dim=-1))
        # The detached positive branch enforces a non-negative forward scale, while the
        # identity residual keeps optimization alive if the initial update points negative.
        bounded = torch.tanh(raw)
        return bounded.clamp_min(0.0).detach() + bounded - bounded.detach()


__all__ = ["LabelFreePosteriorGate"]
