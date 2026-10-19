"""Numerically stable losses for Stage 1 multimodal pretraining."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as functional
from torch import nn


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if mask.dtype != torch.bool:
        raise TypeError("mask must use torch.bool")
    try:
        expanded_mask = torch.broadcast_to(mask, values.shape)
    except RuntimeError as error:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} cannot broadcast to values {tuple(values.shape)}"
        ) from error
    selected_count = expanded_mask.sum()
    if selected_count.item() == 0:
        return values.sum() * 0.0
    return values.masked_select(expanded_mask).mean()


class MaskedReconstructionLoss(nn.Module):
    """Compute L1 or MSE reconstruction only over explicitly masked values."""

    def __init__(self, loss_type: str = "mse") -> None:
        super().__init__()
        if loss_type not in {"mse", "l1"}:
            raise ValueError("loss_type must be 'mse' or 'l1'")
        self.loss_type = loss_type

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
            )
        difference = prediction.float() - target.float()
        values = difference.square() if self.loss_type == "mse" else difference.abs()
        if mask is not None and mask.ndim == values.ndim - 1 and mask.shape[0] == values.shape[0]:
            mask = mask.unsqueeze(1)
        return _masked_mean(values, mask)


class SpectralAngleLoss(nn.Module):
    """Compute mean spectral angle in radians without NaN-producing arccos inputs."""

    def __init__(self, epsilon: float = 1e-6, spectral_dim: int = 1) -> None:
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.epsilon = epsilon
        self.spectral_dim = spectral_dim

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
            )
        prediction_float = prediction.float()
        target_float = target.float()
        dot_product = (prediction_float * target_float).sum(dim=self.spectral_dim)
        prediction_norm = prediction_float.square().sum(dim=self.spectral_dim).sqrt()
        target_norm = target_float.square().sum(dim=self.spectral_dim).sqrt()
        denominator = (prediction_norm * target_norm).clamp_min(self.epsilon)
        cosine = (dot_product / denominator).clamp(
            min=-1.0 + self.epsilon,
            max=1.0 - self.epsilon,
        )
        angles = torch.acos(cosine)
        return _masked_mean(angles, mask)


class CrossModalInfoNCELoss(nn.Module):
    """Symmetric InfoNCE using only explicit, non-null pair identifiers."""

    def __init__(self, temperature: float = 0.07, epsilon: float = 1e-6) -> None:
        super().__init__()
        if temperature <= 0 or epsilon <= 0:
            raise ValueError("temperature and epsilon must be positive")
        self.temperature = temperature
        self.epsilon = epsilon

    def forward(
        self,
        first_features: torch.Tensor,
        second_features: torch.Tensor,
        first_pair_ids: Sequence[str | None],
        second_pair_ids: Sequence[str | None],
    ) -> torch.Tensor:
        if first_features.ndim != 2 or second_features.ndim != 2:
            raise ValueError("features must have shape [B, D]")
        if first_features.shape[1] != second_features.shape[1]:
            raise ValueError("feature dimensions must match")
        if len(first_pair_ids) != len(first_features) or len(second_pair_ids) != len(
            second_features
        ):
            raise ValueError("pair ID counts must match feature batch sizes")

        first = functional.normalize(first_features.float(), dim=-1, eps=self.epsilon)
        second = functional.normalize(second_features.float(), dim=-1, eps=self.epsilon)
        logits = first @ second.transpose(0, 1) / self.temperature
        positive_mask = torch.tensor(
            [
                [first_id is not None and first_id == second_id for second_id in second_pair_ids]
                for first_id in first_pair_ids
            ],
            dtype=torch.bool,
            device=logits.device,
        )
        first_loss = self._directional_loss(logits, positive_mask)
        second_loss = self._directional_loss(logits.transpose(0, 1), positive_mask.transpose(0, 1))
        valid_losses = [loss for loss in (first_loss, second_loss) if loss is not None]
        if not valid_losses:
            return logits.sum() * 0.0
        return torch.stack(valid_losses).mean()

    @staticmethod
    def _directional_loss(
        logits: torch.Tensor, positive_mask: torch.Tensor
    ) -> torch.Tensor | None:
        valid_anchors = positive_mask.any(dim=1)
        if not valid_anchors.any():
            return None
        denominator = torch.logsumexp(logits, dim=1)
        positive_logits = logits.masked_fill(~positive_mask, -torch.inf)
        numerator = torch.logsumexp(positive_logits, dim=1)
        return (denominator[valid_anchors] - numerator[valid_anchors]).mean()


class OptionalClassificationLoss(nn.Module):
    """Cross entropy with optional sample selection for partially labeled batches."""

    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if logits.ndim != 2 or targets.shape != (logits.shape[0],):
            raise ValueError("logits and targets must have shapes [B, K] and [B]")
        valid = targets.ne(self.ignore_index)
        if sample_mask is not None:
            if sample_mask.shape != valid.shape or sample_mask.dtype != torch.bool:
                raise ValueError("sample_mask must be bool with shape [B]")
            valid &= sample_mask
        if not valid.any():
            return logits.sum() * 0.0
        return functional.cross_entropy(logits[valid].float(), targets[valid])


class Stage1LossComposer(nn.Module):
    """Apply configured weights and return every component plus the total loss."""

    def __init__(self, weights: Mapping[str, float]) -> None:
        super().__init__()
        if not weights:
            raise ValueError("at least one loss weight is required")
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("loss weights must be non-negative")
        self.weights = dict(weights)

    def forward(self, losses: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        missing = set(self.weights).difference(losses)
        if missing:
            raise KeyError(f"missing configured losses: {sorted(missing)}")
        components = {name: losses[name] for name in self.weights}
        total = sum(
            (components[name] * weight for name, weight in self.weights.items()),
            start=next(iter(components.values())).new_zeros(()),
        )
        return {**components, "total": total}

