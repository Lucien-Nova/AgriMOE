"""Prototype residuals for long-tailed agricultural disease recognition."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .local_entity_probe import DualLocalEntityProbe, masked_visual_statistics


class DiseasePrototypeBranch(nn.Module):
    """Map frozen visual statistics to a normalized disease-prototype space."""

    def __init__(
        self,
        token_dim: int,
        disease_classes: int,
        *,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        if min(token_dim, disease_classes, hidden_dim, embedding_dim) <= 0:
            raise ValueError("prototype branch dimensions must be positive")
        if temperature <= 0:
            raise ValueError("prototype temperature must be positive")
        self.temperature = temperature
        self.encoder = nn.Sequential(
            nn.LayerNorm(token_dim * 3),
            nn.Linear(token_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.prototypes = nn.Parameter(torch.empty(disease_classes, embedding_dim))
        nn.init.normal_(self.prototypes, std=0.02)

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        statistics = masked_visual_statistics(tokens, token_mask)
        embeddings = F.normalize(self.encoder(statistics), dim=-1)
        prototypes = F.normalize(self.prototypes, dim=-1)
        return embeddings @ prototypes.transpose(0, 1) / self.temperature


class PrototypeResidualEntityProbe(nn.Module):
    """Augment the W3 hierarchical entity probe with a disease proxy classifier."""

    def __init__(
        self,
        base_probe: DualLocalEntityProbe,
        token_dim: int,
        disease_classes: int,
        *,
        hidden_dim: int = 256,
        embedding_dim: int = 128,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.base_probe = base_probe
        self.prototype_branch = DiseasePrototypeBranch(
            token_dim,
            disease_classes,
            hidden_dim=hidden_dim,
            embedding_dim=embedding_dim,
            temperature=temperature,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        compute_prototypes: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        output = self.base_probe(tokens, token_mask)
        output["prototype_logits"] = (
            self.prototype_branch(tokens, token_mask) if compute_prototypes else None
        )
        return output


def standardized_class_scores(scores: torch.Tensor) -> torch.Tensor:
    """Standardize class logits per sample while safely replacing non-finite entries."""

    if scores.ndim != 2:
        raise ValueError("class scores must have shape [B, C]")
    finite = torch.isfinite(scores)
    if not finite.any(dim=1).all():
        raise ValueError("every sample must contain at least one finite class score")
    floor = scores.float().masked_fill(~finite, torch.inf).amin(dim=1, keepdim=True) - 20
    values = torch.where(finite, scores.float(), floor)
    return (values - values.mean(dim=1, keepdim=True)) / values.std(
        dim=1, keepdim=True
    ).clamp_min(1e-6)


def add_prototype_residual(
    disease_logits: torch.Tensor,
    prototype_logits: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """Mix normalized hierarchical and prototype scores with a frozen weight."""

    if disease_logits.shape != prototype_logits.shape:
        raise ValueError("disease and prototype logits must have identical shapes")
    if not 0 <= strength <= 1:
        raise ValueError("prototype residual strength must be in [0, 1]")
    if strength == 0:
        return disease_logits.float()
    return (1 - strength) * standardized_class_scores(
        disease_logits
    ) + strength * standardized_class_scores(
        prototype_logits
    )


def add_confidence_gated_prototype_residual(
    disease_logits: torch.Tensor,
    prototype_logits: torch.Tensor,
    maximum_strength: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce prototype influence when the base is certain or the prototype is diffuse."""

    if disease_logits.shape != prototype_logits.shape:
        raise ValueError("disease and prototype logits must have identical shapes")
    if not 0 <= maximum_strength <= 1:
        raise ValueError("maximum prototype residual strength must be in [0, 1]")
    base_confidence = disease_logits.float().softmax(dim=-1).amax(dim=-1)
    prototype_confidence = prototype_logits.float().softmax(dim=-1).amax(dim=-1)
    gate = maximum_strength * (1.0 - base_confidence) * prototype_confidence
    base_scores = standardized_class_scores(disease_logits)
    prototype_scores = standardized_class_scores(prototype_logits)
    mixed = (1.0 - gate[:, None]) * base_scores + gate[:, None] * prototype_scores
    return mixed, gate


__all__ = [
    "DiseasePrototypeBranch",
    "PrototypeResidualEntityProbe",
    "add_confidence_gated_prototype_residual",
    "add_prototype_residual",
    "standardized_class_scores",
]
