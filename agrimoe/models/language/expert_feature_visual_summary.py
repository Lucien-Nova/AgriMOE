"""Trainable decoder summaries built from frozen atomic visual experts."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional
from typing_extensions import Any

from agrimoe.data import Stage2Batch

FEATURE_DIMS = {
    "visual_spatial_mean": 256,
    "visual_band_mean": 256,
    "visual_anchor": 128,
    "pooled_query": 128,
    "query_mean": 128,
    "query_std": 128,
}


def masked_mean_or_zero(
    values: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool present tokens and return zero for a missing token family."""

    if values.ndim != 3 or mask.shape != values.shape[:2]:
        raise ValueError("masked expert features do not align")
    if mask.dtype != torch.bool:
        raise TypeError("expert-feature mask must be boolean")
    available = mask.any(dim=1)
    weights = mask[:, :, None].to(values.dtype)
    pooled = (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
    return pooled.masked_fill(~available[:, None], 0.0), available


def atomic_expert_features(
    batch: Stage2Batch, predictions: dict[str, Any]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Reproduce the six frozen feature families selected by the native probe."""

    token_types = batch.token_type_ids
    if token_types is None:
        token_types = torch.zeros_like(batch.modality_ids)
    if token_types.shape != batch.visual_mask.shape or token_types.dtype != torch.long:
        raise ValueError("visual token types do not align with the Stage 2 batch")
    spatial, spatial_available = masked_mean_or_zero(
        batch.visual_tokens, batch.visual_mask & (token_types == 0)
    )
    band, band_available = masked_mean_or_zero(
        batch.visual_tokens, batch.visual_mask & (token_types == 1)
    )
    visual_anchor = predictions.get("visual_anchor")
    pooled_query = predictions.get("pooled_query")
    query_tokens = predictions.get("query_tokens")
    query_mask = predictions.get("query_mask")
    if not all(
        isinstance(value, torch.Tensor)
        for value in (visual_anchor, pooled_query, query_tokens, query_mask)
    ):
        raise TypeError("Query-Former predictions lack registered expert features")
    if query_mask.dtype != torch.bool:
        raise TypeError("Query-Former query mask must be boolean")
    query_mean, query_available = masked_mean_or_zero(query_tokens, query_mask)
    centered = query_tokens - query_mean[:, None, :]
    query_variance, _ = masked_mean_or_zero(centered.square(), query_mask)
    features = {
        "visual_spatial_mean": spatial,
        "visual_band_mean": band,
        "visual_anchor": visual_anchor,
        "pooled_query": pooled_query,
        "query_mean": query_mean,
        "query_std": query_variance.clamp_min(0).sqrt(),
    }
    availability = {
        "visual_spatial_mean": spatial_available,
        "visual_band_mean": band_available,
        "visual_anchor": torch.ones_like(query_available),
        "pooled_query": torch.ones_like(query_available),
        "query_mean": query_available,
        "query_std": query_available,
    }
    batch_size = len(batch.visual_tokens)
    for name, expected_dim in FEATURE_DIMS.items():
        value = features[name]
        if value.shape != (batch_size, expected_dim):
            raise ValueError(f"atomic expert feature has invalid shape: {name}")
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"atomic expert feature is not finite: {name}")
    return features, availability


class ExpertFeatureVisualSummary(nn.Module):
    """Add a zero-initialized rich-expert residual to the pooled Query feature."""

    def __init__(self, *, output_dim: int = 128, rank: int = 64) -> None:
        super().__init__()
        if min(output_dim, rank) <= 0:
            raise ValueError("expert summary dimensions must be positive")
        if FEATURE_DIMS["pooled_query"] != output_dim:
            raise ValueError("output_dim must preserve the pooled-query parent shape")
        self.feature_names = tuple(FEATURE_DIMS)
        self.feature_norms = nn.ModuleDict(
            {name: nn.LayerNorm(size) for name, size in FEATURE_DIMS.items()}
        )
        self.feature_projections = nn.ModuleDict(
            {
                name: nn.Linear(size, rank, bias=False)
                for name, size in FEATURE_DIMS.items()
            }
        )
        self.output_projection = nn.Linear(
            rank * len(self.feature_names), output_dim, bias=False
        )
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.output_projection.weight)

    def forward(
        self, batch: Stage2Batch, predictions: dict[str, Any]
    ) -> torch.Tensor:
        features, availability = atomic_expert_features(batch, predictions)
        parameter_dtype = self.output_projection.weight.dtype
        projected = []
        for name in self.feature_names:
            value = self.feature_norms[name](features[name].to(parameter_dtype))
            value = self.feature_projections[name](value)
            projected.append(
                value * availability[name][:, None].to(value.dtype)
            )
        fused = functional.silu(torch.cat(projected, dim=-1))
        residual = self.output_projection(fused)
        pooled = features["pooled_query"]
        return pooled + (
            residual * torch.sigmoid(self.gate_logit)
        ).to(pooled.dtype)


__all__ = [
    "ExpertFeatureVisualSummary",
    "FEATURE_DIMS",
    "atomic_expert_features",
    "masked_mean_or_zero",
]
