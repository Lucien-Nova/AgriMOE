"""Baseline-anchored crop-conditional disease residual for W18-B-D2."""

from __future__ import annotations

import torch
from torch import nn

from .local_entity_probe import masked_visual_statistics


class AnchoredConditionalDiseaseResidual(nn.Module):
    """Learn a bounded hierarchy while preserving frozen control logits at init."""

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
        maximum_residual: float = 2.0,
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
            raise ValueError("anchored residual dimensions must be positive")
        if not 0 <= dropout < 1 or maximum_residual <= 0:
            raise ValueError("invalid anchored residual dropout or bound")
        self.crop_classes = crop_classes
        self.disease_classes = disease_classes
        self.question_task_classes = question_task_classes
        self.unknown_disease_evidence = disease_classes
        self.maximum_residual = float(maximum_residual)

        self.visual_encoder = nn.Sequential(
            nn.LayerNorm(token_dim * 3),
            nn.Linear(token_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.task_embedding = nn.Embedding(question_task_classes, context_dim)
        self.disease_evidence_embedding = nn.Embedding(disease_classes + 1, context_dim)
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim + context_dim * 2),
            nn.Linear(hidden_dim + context_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.crop_factors = nn.Embedding(crop_classes, crop_adapter_rank)
        self.crop_adapter = nn.Linear(crop_adapter_rank, hidden_dim, bias=False)
        self.residual_classifier = nn.Linear(hidden_dim, disease_classes)
        # Zero initialization makes every crop conditional equal the frozen baseline.
        nn.init.zeros_(self.residual_classifier.weight)
        nn.init.zeros_(self.residual_classifier.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        question_task_ids: torch.Tensor,
        disease_evidence: torch.Tensor,
        base_disease_logits: torch.Tensor,
        crop_posterior: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Add bounded conditional residuals and marginalize over frozen crop mass."""

        batch_size = tokens.shape[0]
        if question_task_ids.shape != (batch_size,):
            raise ValueError("question task IDs must have shape [B]")
        if disease_evidence.shape != (batch_size,):
            raise ValueError("disease evidence must have shape [B]")
        if base_disease_logits.shape != (batch_size, self.disease_classes):
            raise ValueError("base disease logits must have shape [B, disease_classes]")
        if crop_posterior.shape != (batch_size, self.crop_classes):
            raise ValueError("crop posterior must have shape [B, crop_classes]")
        if ((question_task_ids < 0) | (question_task_ids >= self.question_task_classes)).any():
            raise ValueError("question task ID is outside the configured vocabulary")
        if ((disease_evidence < -1) | (disease_evidence >= self.disease_classes)).any():
            raise ValueError("disease evidence is outside the configured vocabulary")
        if (crop_posterior < 0).any() or (crop_posterior.sum(-1) <= 0).any():
            raise ValueError("crop posterior must contain non-negative positive-mass rows")

        visual = self.visual_encoder(masked_visual_statistics(tokens, token_mask))
        evidence_indices = disease_evidence.masked_fill(
            disease_evidence < 0, self.unknown_disease_evidence
        )
        context = torch.cat(
            (
                visual,
                self.task_embedding(question_task_ids),
                self.disease_evidence_embedding(evidence_indices),
            ),
            dim=-1,
        )
        hidden = self.context_encoder(context)
        crop_ids = torch.arange(self.crop_classes, device=tokens.device)
        adapters = self.crop_adapter(self.crop_factors(crop_ids))
        conditional_hidden = hidden[:, None, :] + adapters[None, :, :]
        residual = self.maximum_residual * torch.tanh(
            self.residual_classifier(conditional_hidden)
        )
        conditional_logits = base_disease_logits[:, None, :] + residual
        posterior = crop_posterior / crop_posterior.sum(-1, keepdim=True)
        disease_log_probs = torch.logsumexp(
            posterior.clamp_min(1e-12).log()[:, :, None]
            + conditional_logits.log_softmax(dim=-1),
            dim=1,
        )
        return {
            "conditional_disease_logits": conditional_logits,
            "disease_log_probs": disease_log_probs,
            "residual_logits": residual,
        }


__all__ = ["AnchoredConditionalDiseaseResidual"]
