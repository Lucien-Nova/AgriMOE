"""Role-isolated conditional residuals for W18-B-D3."""

from __future__ import annotations

import torch
from torch import nn

from .local_entity_probe import masked_visual_statistics


def finite_support_kl_divergence(
    candidate_log_probs: torch.Tensor, control_logits: torch.Tensor
) -> torch.Tensor:
    """Distill only classes with nonzero control mass, including sparse logits."""

    if candidate_log_probs.shape != control_logits.shape or candidate_log_probs.ndim != 2:
        raise ValueError("candidate and control distributions must share shape [B, C]")
    control_log_probs = control_logits.log_softmax(dim=-1)
    support = torch.isfinite(control_log_probs)
    if not support.any(dim=-1).all():
        raise ValueError("every control row must contain finite probability support")

    # W17 uses -inf outside valid crop-disease pairs. Mask both operands before
    # subtraction so zero-mass classes cannot create the undefined 0 * inf term.
    safe_control = torch.where(support, control_log_probs, torch.zeros_like(control_log_probs))
    safe_candidate = torch.where(
        support, candidate_log_probs, torch.zeros_like(candidate_log_probs)
    )
    probabilities = safe_control.exp() * support
    divergence = (probabilities * (safe_control - safe_candidate)).sum(dim=-1).mean()
    if not torch.isfinite(divergence):
        raise FloatingPointError("finite-support KL produced a non-finite value")
    return divergence


class _ConditionalResidualBranch(nn.Module):
    """One independently parameterized role branch with zero-initialized output."""

    def __init__(
        self,
        pooled_dim: int,
        crop_classes: int,
        disease_classes: int,
        question_task_classes: int,
        hidden_dim: int,
        context_dim: int,
        crop_adapter_rank: int,
        dropout: float,
        *,
        use_disease_evidence: bool,
    ) -> None:
        super().__init__()
        self.use_disease_evidence = use_disease_evidence
        self.disease_classes = disease_classes
        self.visual_encoder = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.task_embedding = nn.Embedding(question_task_classes, context_dim)
        input_dim = hidden_dim + context_dim
        self.disease_evidence_embedding = None
        if use_disease_evidence:
            self.disease_evidence_embedding = nn.Embedding(disease_classes + 1, context_dim)
            input_dim += context_dim
        self.context_encoder = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.crop_factors = nn.Embedding(crop_classes, crop_adapter_rank)
        self.crop_adapter = nn.Linear(crop_adapter_rank, hidden_dim, bias=False)
        self.residual_classifier = nn.Linear(hidden_dim, disease_classes)
        nn.init.zeros_(self.residual_classifier.weight)
        nn.init.zeros_(self.residual_classifier.bias)

    def forward(
        self,
        pooled_visual: torch.Tensor,
        question_task_ids: torch.Tensor,
        disease_evidence: torch.Tensor,
    ) -> torch.Tensor:
        context = [
            self.visual_encoder(pooled_visual),
            self.task_embedding(question_task_ids),
        ]
        if self.use_disease_evidence:
            if self.disease_evidence_embedding is None:
                raise RuntimeError("explicit residual branch lacks evidence embedding")
            evidence = disease_evidence.masked_fill(disease_evidence < 0, self.disease_classes)
            context.append(self.disease_evidence_embedding(evidence))
        hidden = self.context_encoder(torch.cat(context, dim=-1))
        crop_ids = torch.arange(len(self.crop_factors.weight), device=hidden.device)
        adapters = self.crop_adapter(self.crop_factors(crop_ids))
        return self.residual_classifier(hidden[:, None, :] + adapters[None, :, :])


class RoleGatedConditionalDiseaseResidual(nn.Module):
    """Keep target and absent gradients isolated while protecting unsafe roles."""

    ABSENT_ROLE = 0
    TARGET_ROLE = 1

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
        maximum_residual: float = 1.5,
    ) -> None:
        super().__init__()
        if (
            min(
                token_dim,
                crop_classes,
                disease_classes,
                question_task_classes,
                hidden_dim,
                context_dim,
                crop_adapter_rank,
            )
            <= 0
        ):
            raise ValueError("role-gated residual dimensions must be positive")
        if not 0 <= dropout < 1 or maximum_residual <= 0:
            raise ValueError("invalid role-gated residual dropout or bound")
        self.crop_classes = crop_classes
        self.disease_classes = disease_classes
        self.question_task_classes = question_task_classes
        self.maximum_residual = float(maximum_residual)
        common = {
            "pooled_dim": token_dim * 3,
            "crop_classes": crop_classes,
            "disease_classes": disease_classes,
            "question_task_classes": question_task_classes,
            "hidden_dim": hidden_dim,
            "context_dim": context_dim,
            "crop_adapter_rank": crop_adapter_rank,
            "dropout": dropout,
        }
        self.implicit_branch = _ConditionalResidualBranch(**common, use_disease_evidence=False)
        self.explicit_branch = _ConditionalResidualBranch(**common, use_disease_evidence=True)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        question_task_ids: torch.Tensor,
        disease_role_ids: torch.Tensor,
        disease_evidence: torch.Tensor,
        base_disease_logits: torch.Tensor,
        crop_posterior: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Route target/absent rows and leave comparison/ambiguous rows unchanged."""

        batch_size = tokens.shape[0]
        expected = (batch_size,)
        if any(
            value.shape != expected
            for value in (question_task_ids, disease_role_ids, disease_evidence)
        ):
            raise ValueError("role-gated question metadata must have shape [B]")
        if base_disease_logits.shape != (batch_size, self.disease_classes):
            raise ValueError("base disease logits must have shape [B, disease_classes]")
        if crop_posterior.shape != (batch_size, self.crop_classes):
            raise ValueError("crop posterior must have shape [B, crop_classes]")
        if (crop_posterior < 0).any() or (crop_posterior.sum(-1) <= 0).any():
            raise ValueError("crop posterior must contain non-negative positive-mass rows")

        pooled = masked_visual_statistics(tokens, token_mask)
        implicit = self.implicit_branch(pooled, question_task_ids, disease_evidence)
        explicit = self.explicit_branch(pooled, question_task_ids, disease_evidence)
        implicit_mask = (disease_role_ids == self.ABSENT_ROLE)[:, None, None]
        explicit_mask = (disease_role_ids == self.TARGET_ROLE)[:, None, None]
        raw_residual = torch.where(
            explicit_mask,
            explicit,
            torch.where(implicit_mask, implicit, torch.zeros_like(implicit)),
        )
        residual = self.maximum_residual * torch.tanh(raw_residual)
        conditional_logits = base_disease_logits[:, None, :] + residual
        disease_support = torch.isfinite(base_disease_logits)
        if not disease_support.any(dim=-1).all():
            raise ValueError("every base disease row must contain finite support")
        # A finite floor avoids undefined logsumexp gradients for classes whose
        # W17 logits are -inf under every crop; their output is masked back below.
        stable_conditional_logits = conditional_logits.masked_fill(
            ~disease_support[:, None, :], -1e4
        )
        posterior = crop_posterior / crop_posterior.sum(-1, keepdim=True)
        disease_log_probs = torch.logsumexp(
            posterior.clamp_min(1e-12).log()[:, :, None]
            + stable_conditional_logits.log_softmax(dim=-1),
            dim=1,
        )
        disease_log_probs = disease_log_probs.masked_fill(~disease_support, -torch.inf)
        safe_role = (disease_role_ids == self.ABSENT_ROLE) | (disease_role_ids == self.TARGET_ROLE)
        base_log_probs = base_disease_logits.log_softmax(dim=-1)
        disease_log_probs = torch.where(safe_role[:, None], disease_log_probs, base_log_probs)
        return {
            "conditional_disease_logits": stable_conditional_logits,
            "disease_log_probs": disease_log_probs,
            "residual_logits": residual,
        }


__all__ = [
    "RoleGatedConditionalDiseaseResidual",
    "finite_support_kl_divergence",
]
