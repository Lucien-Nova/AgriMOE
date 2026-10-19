"""Class-balanced supervised contrastive helpers for frozen visual probes."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .local_entity_probe import (
    DualLocalEntityProbe,
    LocalEntityBranch,
    masked_visual_statistics,
)


def disease_branch_hidden(
    branch: LocalEntityBranch,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
) -> torch.Tensor:
    """Return the pre-dropout hidden representation used by the disease classifier."""

    global_statistics = None
    if branch.pooling in {"global", "fused"}:
        global_statistics = masked_visual_statistics(tokens, token_mask)
    if branch.pooling == "global":
        pooled = global_statistics
    else:
        if branch.local_pool is None:
            raise RuntimeError("local disease branch has no attention pool")
        pooled, _ = branch.local_pool(tokens, token_mask)
        if global_statistics is not None:
            pooled = torch.cat((global_statistics, pooled), dim=1)
    if pooled is None or len(branch.classifier) != 5:
        raise RuntimeError("unexpected disease classifier architecture")
    return branch.classifier[:3](pooled)


def forward_with_disease_hidden(
    model: DualLocalEntityProbe,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
) -> tuple[dict[str, torch.Tensor | None], torch.Tensor]:
    """Preserve the native forward order while exposing its disease representation."""

    crop_logits, crop_attention = model.crop(tokens, token_mask)
    disease_hidden = disease_branch_hidden(model.disease, tokens, token_mask)
    disease_logits = model.disease.classifier[4](model.disease.classifier[3](disease_hidden))
    pair_logits = None
    pair_attention = None
    if model.pair is not None:
        pair_logits, pair_attention = model.pair(tokens, token_mask)
    return (
        {
            "crop_logits": crop_logits,
            "disease_logits": disease_logits,
            "pair_logits": pair_logits,
            "crop_attention": crop_attention,
            "disease_attention": None,
            "pair_attention": pair_attention,
        },
        disease_hidden,
    )


def class_balanced_supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Average SupCon anchors with equal total weight for every present class."""

    if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
        raise ValueError("embeddings and labels must have shapes [N, D] and [N]")
    if len(labels) < 2 or temperature <= 0:
        raise ValueError("contrastive batches need at least two rows and positive temperature")
    normalized = F.normalize(embeddings.float(), dim=-1)
    similarities = normalized @ normalized.transpose(0, 1) / temperature
    self_mask = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive_mask = labels[:, None].eq(labels[None, :]) & ~self_mask
    positive_counts = positive_mask.sum(dim=1)
    valid = positive_counts > 0
    if not valid.any():
        raise ValueError("supervised contrastive batch contains no positive pair")

    # Subtracting a detached row maximum keeps the log-softmax numerically stable.
    stabilized = similarities - similarities.max(dim=1, keepdim=True).values.detach()
    denominator = torch.logsumexp(stabilized.masked_fill(self_mask, -torch.inf), dim=1)
    log_probability = stabilized - denominator[:, None]
    mean_positive_log_probability = (
        log_probability.masked_fill(~positive_mask, 0.0).sum(dim=1)
        / positive_counts.clamp_min(1)
    )

    class_counts = torch.bincount(labels[valid], minlength=int(labels.max()) + 1).float()
    anchor_weights = class_counts[labels[valid]].reciprocal()
    return -(
        anchor_weights * mean_positive_log_probability[valid]
    ).sum() / anchor_weights.sum()


__all__ = [
    "class_balanced_supervised_contrastive_loss",
    "disease_branch_hidden",
    "forward_with_disease_hidden",
]
