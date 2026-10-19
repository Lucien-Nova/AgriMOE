"""Factorized crop-conditioned disease probe for frozen visual tokens."""

from __future__ import annotations

import torch
from torch import nn

from .local_entity_probe import masked_visual_statistics


class FactorizedConditionalEntityProbe(nn.Module):
    """Model crop posterior and crop-conditional disease probabilities explicitly."""

    def __init__(
        self,
        token_dim: int,
        crop_classes: int,
        disease_classes: int,
        question_task_classes: int,
        *,
        hidden_dim: int = 256,
        context_dim: int = 64,
        crop_adapter_rank: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(
            token_dim,
            crop_classes,
            disease_classes,
            question_task_classes,
            hidden_dim,
            context_dim,
            crop_adapter_rank,
        ) <= 0:
            raise ValueError("factorized entity-probe dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("factorized entity-probe dropout must be in [0, 1)")
        self.crop_classes = crop_classes
        self.disease_classes = disease_classes
        self.question_task_classes = question_task_classes
        self.unknown_disease_evidence = disease_classes

        pooled_dim = token_dim * 3
        self.visual_encoder = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.task_embedding = nn.Embedding(question_task_classes, context_dim)
        # The final embedding is a learned no-explicit-target state, not an unknown label.
        self.disease_evidence_embedding = nn.Embedding(disease_classes + 1, context_dim)
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim + context_dim * 2),
            nn.Linear(hidden_dim + context_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.crop_classifier = nn.Linear(hidden_dim, crop_classes)
        self.disease_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Shared low-rank crop factors avoid one independent disease classifier per crop.
        self.crop_factors = nn.Embedding(crop_classes, crop_adapter_rank)
        self.crop_adapter = nn.Linear(crop_adapter_rank, hidden_dim, bias=False)
        self.disease_classifier = nn.Linear(hidden_dim, disease_classes)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        question_task_ids: torch.Tensor,
        disease_evidence: torch.Tensor,
        *,
        crop_posterior: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return crop logits, conditional disease logits, and soft-marginal log scores."""

        batch_size = tokens.shape[0]
        if question_task_ids.shape != (batch_size,):
            raise ValueError("question task IDs must have shape [B]")
        if disease_evidence.shape != (batch_size,):
            raise ValueError("disease evidence must have shape [B]")
        if ((question_task_ids < 0) | (question_task_ids >= self.question_task_classes)).any():
            raise ValueError("question task ID is outside the configured vocabulary")
        if ((disease_evidence < -1) | (disease_evidence >= self.disease_classes)).any():
            raise ValueError("disease evidence is outside the configured vocabulary")

        visual = self.visual_encoder(masked_visual_statistics(tokens, token_mask))
        evidence_indices = disease_evidence.masked_fill(
            disease_evidence < 0, self.unknown_disease_evidence
        )
        question_context = torch.cat(
            (
                self.task_embedding(question_task_ids),
                self.disease_evidence_embedding(evidence_indices),
            ),
            dim=-1,
        )
        fused = self.context_encoder(torch.cat((visual, question_context), dim=-1))
        crop_logits = self.crop_classifier(fused)
        disease_base = self.disease_encoder(fused)

        crop_ids = torch.arange(self.crop_classes, device=tokens.device)
        adapters = self.crop_adapter(self.crop_factors(crop_ids))
        conditional_hidden = disease_base[:, None, :] + adapters[None, :, :]
        conditional_logits = self.disease_classifier(conditional_hidden)

        if crop_posterior is None:
            posterior = crop_logits.softmax(dim=-1)
        else:
            if crop_posterior.shape != (batch_size, self.crop_classes):
                raise ValueError("crop posterior must have shape [B, crop_classes]")
            if (crop_posterior < 0).any():
                raise ValueError("crop posterior cannot contain negative values")
            normalizer = crop_posterior.sum(dim=-1, keepdim=True)
            if (normalizer <= 0).any():
                raise ValueError("crop posterior rows must have positive mass")
            posterior = crop_posterior / normalizer

        # Exact probability marginalization retains uncertainty from the crop head.
        conditional_log_probs = conditional_logits.log_softmax(dim=-1)
        disease_log_probs = torch.logsumexp(
            posterior.clamp_min(1e-12).log()[:, :, None] + conditional_log_probs,
            dim=1,
        )
        return {
            "crop_logits": crop_logits,
            "crop_posterior": posterior,
            "conditional_disease_logits": conditional_logits,
            "disease_log_probs": disease_log_probs,
        }


__all__ = ["FactorizedConditionalEntityProbe"]
