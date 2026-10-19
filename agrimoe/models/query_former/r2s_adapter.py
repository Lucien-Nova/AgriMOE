"""R2-S Query-Former repairs isolated from the accepted Stage 2 topology."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class R2SQuestionQueryAdapter(nn.Module):
    """Append dedicated question-conditioned queries without changing parent tensors."""

    def __init__(self, text_dim: int, hidden_dim: int, query_count: int = 4) -> None:
        super().__init__()
        if min(text_dim, hidden_dim, query_count) <= 0:
            raise ValueError("R2-S question-query dimensions must be positive")
        self.text_norm = nn.LayerNorm(text_dim)
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.query_offsets = nn.Parameter(torch.empty(query_count, hidden_dim))
        self.query_scale = nn.Parameter(torch.tensor(0.05))
        nn.init.normal_(self.query_offsets, std=0.02)

    def forward(
        self, text_embeddings: torch.Tensor, text_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if text_embeddings.ndim != 2:
            raise ValueError("text_embeddings must have shape [B, text_dim]")
        if text_mask.shape != text_embeddings.shape[:1] or text_mask.dtype != torch.bool:
            raise ValueError("text_mask must be bool with shape [B]")
        projected = torch.tanh(self.text_projection(self.text_norm(text_embeddings)))
        queries = (
            self.query_scale * projected[:, None, :]
            + self.query_offsets[None, :, :]
        )
        queries = queries.masked_fill(~text_mask[:, None, None], 0.0)
        return queries, text_mask[:, None].expand(-1, len(self.query_offsets))


class R2SVisualAnchor(nn.Module):
    """Preserve a pooled visual residual alongside compressed Q-Former queries."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("R2-S visual-anchor dimensions must be positive")
        self.hidden_dim = hidden_dim
        # The exact-zero gate makes C2/C3 parent-equivalent before R2-S optimization.
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
    ) -> torch.Tensor:
        if visual_tokens.ndim != 3 or visual_mask.shape != visual_tokens.shape[:2]:
            raise ValueError("visual tokens and mask do not align")
        pooled = (visual_tokens * visual_mask[:, :, None]).sum(dim=1)
        pooled = pooled / visual_mask.sum(dim=1, keepdim=True).clamp_min(1)
        # The anchor is a fixed target for this forward; gradients still reach the ordinary
        # visual-projector path through Q-Former, but cannot move the target to collapse loss.
        anchor = pooled.detach()
        return anchor


class R2SVisualConceptResidual(nn.Module):
    """Predict a zero-initialized concept-logit residual from visual evidence only."""

    def __init__(self, hidden_dim: int, vocabulary_size: int) -> None:
        super().__init__()
        if min(hidden_dim, vocabulary_size) <= 0:
            raise ValueError("visual concept residual dimensions must be positive")
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, vocabulary_size)
        # Exact-zero initialization preserves V2 predictions before V3 optimization while
        # allowing the first backward pass to update this classifier directly.
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, visual_anchor: torch.Tensor) -> torch.Tensor:
        if visual_anchor.ndim != 2:
            raise ValueError("visual_anchor must have shape [B, D]")
        return self.classifier(self.input_norm(visual_anchor))


def visual_anchor_alignment_loss(
    pooled_query: torch.Tensor,
    visual_anchor: torch.Tensor,
    pair_ids: tuple[str | None, ...],
    temperature: float = 0.1,
) -> torch.Tensor:
    """Align each Q-Former summary with its frozen visual anchor using in-batch negatives."""

    if pooled_query.shape != visual_anchor.shape or pooled_query.ndim != 2:
        raise ValueError("pooled_query and visual_anchor must share shape [B, D]")
    if len(pair_ids) != len(pooled_query):
        raise ValueError("pair ID count must match the R2-S batch")
    if len(pooled_query) < 2:
        return pooled_query.sum() * 0.0
    first = F.normalize(pooled_query.float(), dim=-1)
    second = F.normalize(visual_anchor.float(), dim=-1)
    logits = first @ second.transpose(0, 1) / temperature
    positive = torch.tensor(
        [
            [first_id is not None and first_id == second_id for second_id in pair_ids]
            for first_id in pair_ids
        ],
        dtype=torch.bool,
        device=logits.device,
    )
    if not positive.any(dim=1).all():
        raise ValueError("every R2-S sample requires an explicit positive pair ID")

    def direction(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denominator = torch.logsumexp(values, dim=1)
        numerator = torch.logsumexp(values.masked_fill(~mask, -torch.inf), dim=1)
        return (denominator - numerator).mean()

    return 0.5 * (direction(logits, positive) + direction(logits.T, positive.T))
