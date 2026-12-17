"""Opt-in zero-initialized visual-mean residual; never consumes annotations/text."""

from __future__ import annotations

from types import MethodType

import torch
from torch import nn


class CachedVisualPrefixResidual(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        if min(input_dim, hidden_dim) <= 0:
            raise ValueError("Positive residual dimensions required")
        self.input_dim = input_dim
        self.norm = nn.LayerNorm(input_dim, elementwise_affine=False)
        self.projection = nn.Linear(input_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, prefix, mask, visual_mean):
        if prefix.ndim != 3 or mask.shape != prefix.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Prefix/mask shapes or type differ")
        if visual_mean.shape != (prefix.shape[0], self.input_dim):
            raise ValueError("Visual mean shape differs")
        if not bool(torch.isfinite(visual_mean).all()):
            raise ValueError("Visual mean must be finite")
        delta = self.projection(self.norm(visual_mean)).to(prefix.dtype)
        count = mask.sum(1).clamp_min(1).to(prefix.dtype).sqrt()
        value = prefix + delta[:, None, :] / count[:, None, None]
        return torch.where(mask[:, :, None], value, prefix)


def install_cached_visual_prefix_residual(model, input_dim: int = 256) -> None:
    """Opt-in installation; preserve hash-frozen shared/historical bridge source."""
    if getattr(model, "cached_visual_prefix_residual", None) is not None:
        raise RuntimeError("cached visual prefix residual already enabled")
    reference = model.visual_to_language[1].weight
    model.cached_visual_prefix_residual = CachedVisualPrefixResidual(
        input_dim, int(model.language_model.config.hidden_size)
    ).to(device=reference.device)
    stage2_forward = model.stage2_model.forward

    def stage2_with_mean(self, batch):
        result = stage2_forward(batch)
        clean = batch.visual_tokens.masked_fill(~batch.visual_mask[:, :, None], 0.0)
        mean = clean.sum(1) / batch.visual_mask.sum(1, keepdim=True).clamp_min(1)
        result["predictions"]["input_visual_mean"] = mean
        return result

    model.stage2_model.forward = MethodType(stage2_with_mean, model.stage2_model)
    original = model._prepare_visual_queries

    def prepare(self, predictions):
        prefix = original(predictions)
        return self.cached_visual_prefix_residual(
            prefix, predictions["query_mask"], predictions["input_visual_mean"]
        )

    model._prepare_visual_queries = MethodType(prepare, model)
