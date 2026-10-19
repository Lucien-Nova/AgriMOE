"""Confidence-gated semantic fallback routing for Stage 3 Revision 3."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .semantic import SemanticRouterContext
from .semantic_revision2 import (
    Revision2ConditionBranches,
    Revision2ConditionEncoder,
    Revision2SemanticMoEConfig,
    Revision2SemanticSparseMoE,
)


@dataclass(frozen=True)
class Revision3SemanticMoEConfig(Revision2SemanticMoEConfig):
    """Configure a bounded semantic residual around a frozen Token Top-2 Router."""

    confidence_bias: float = -4.0
    router_kl_weight: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.confidence_bias > 0:
            raise ValueError("confidence_bias must be non-positive for safe fallback")
        if self.router_kl_weight < 0:
            raise ValueError("router_kl_weight must be non-negative")


class Revision3ConfidenceGate(nn.Module):
    """Predict one continuous semantic confidence from Task, Concept, and vision."""

    def __init__(self, condition_dim: int, bias: float) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(3 * condition_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, 1),
        )
        # A zero final weight and -4 bias start every sample near the Token Router.
        nn.init.zeros_(self.projection[2].weight)
        nn.init.constant_(self.projection[2].bias, bias)

    def forward(self, branches: Revision2ConditionBranches) -> torch.Tensor:
        gate_input = torch.cat(
            (branches.task, branches.concept, branches.visual), dim=-1
        )
        return torch.sigmoid(self.projection(gate_input))


class Revision3ConditionEncoder(Revision2ConditionEncoder):
    """Gate each semantic branch without changing the common Token Router."""

    def __init__(self, config: Revision3SemanticMoEConfig) -> None:
        super().__init__(config)
        self.confidence_gate = Revision3ConfidenceGate(
            config.condition_dim, config.confidence_bias
        )
        if self.visual_projection is not None:
            # Revision 2 used two consecutive zero projections on the visual path. A normal
            # condition projection keeps the total residual exactly zero at initialization
            # because the downstream Router projection remains zero, while allowing gradients
            # to reach visual routing immediately.
            nn.init.normal_(self.visual_projection[1].weight, std=0.02)
        self.last_confidence: torch.Tensor | None = None

    def forward(self, context: SemanticRouterContext) -> Revision2ConditionBranches:
        branches = super().forward(context)
        confidence = self.confidence_gate(branches)
        self.last_confidence = confidence.detach()
        # Modality is intentionally excluded from R3 candidate selection. It remains a zero
        # branch so the inherited routing topology stays checkpoint-compatible with Revision 2.
        return Revision2ConditionBranches(
            task=branches.task * confidence,
            concept=branches.concept * confidence,
            modality=torch.zeros_like(branches.modality),
            visual=branches.visual * confidence,
        )


def router_kl_divergence(
    student_probabilities: torch.Tensor,
    teacher_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Return mean token-wise KL(Teacher Token Router || Student Router)."""

    if student_probabilities.shape != teacher_probabilities.shape:
        raise ValueError("teacher and student Router probabilities must have equal shape")
    if student_probabilities.ndim != 3:
        raise ValueError("Router probabilities must have shape [B, S, E]")
    teacher = teacher_probabilities.detach().to(student_probabilities.dtype)
    return (
        teacher
        * (
            teacher.clamp_min(1e-9).log()
            - student_probabilities.clamp_min(1e-9).log()
        )
    ).sum(dim=-1).mean()


class Revision3SemanticSparseMoE(Revision2SemanticSparseMoE):
    """Add confidence-gated semantics while preserving the trained M2 experts."""

    def __init__(self, dense_ffn: nn.Module, config: Revision3SemanticMoEConfig) -> None:
        super().__init__(dense_ffn, config)
        self.config = config
        self.condition_encoder = Revision3ConditionEncoder(config)
        self.semantic_enabled = False
        self.teacher_probabilities: torch.Tensor | None = None
        self.last_router_kl = torch.tensor(0.0)
        self.router.set_semantic_progress(0.0)

    def set_semantic_enabled(self, enabled: bool) -> None:
        self.semantic_enabled = enabled
        self.router.set_semantic_progress(1.0 if enabled else 0.0)

    def set_teacher_probabilities(self, probabilities: torch.Tensor | None) -> None:
        self.teacher_probabilities = probabilities

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The inherited sparse dispatch is unchanged; only its condition branches are gated.
        output = super().forward(hidden_states)
        probabilities = self.router.last_probabilities
        if probabilities is None or self.teacher_probabilities is None:
            self.last_router_kl = output.sum() * 0.0
        else:
            self.last_router_kl = router_kl_divergence(
                probabilities, self.teacher_probabilities
            )
        return output

    def auxiliary_loss(self) -> torch.Tensor:
        return super().auxiliary_loss() + self.config.router_kl_weight * self.last_router_kl

    def semantic_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only newly introduced R3 branch tensors for exact branch forks."""

        state: dict[str, torch.Tensor] = {}
        for name, tensor in self.condition_encoder.state_dict().items():
            state[f"condition_encoder.{name}"] = tensor.detach().cpu()
        for branch_name in ("task_projection", "concept_projection", "visual_projection"):
            projection = getattr(self.router, branch_name)
            for name, tensor in projection.state_dict().items():
                state[f"router.{branch_name}.{name}"] = tensor.detach().cpu()
        return state

    def load_semantic_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Restore the frozen parent initialization of every trainable R3 branch."""

        own_state = self.state_dict()
        expected = set(self.semantic_state_dict())
        observed = set(state)
        if observed != expected:
            missing = sorted(expected.difference(observed))
            unexpected = sorted(observed.difference(expected))
            raise ValueError(
                f"R3 semantic branch state mismatch: missing={missing[:4]} "
                f"unexpected={unexpected[:4]}"
            )
        with torch.no_grad():
            for name, tensor in state.items():
                own_state[name].copy_(tensor.to(own_state[name].device, own_state[name].dtype))

    def enable_student_parameters(self) -> None:
        """Unfreeze only the pre-registered Task, Concept, visual, and gate branches."""

        self.requires_grad_(False)
        condition_modules = (
            self.condition_encoder.task_embedding,
            self.condition_encoder.task_norm,
            self.condition_encoder.concept_embedding,
            self.condition_encoder.concept_norm,
            self.condition_encoder.visual_projection,
            self.condition_encoder.confidence_gate,
            self.router.task_projection,
            self.router.concept_projection,
            self.router.visual_projection,
        )
        for module in condition_modules:
            if module is not None:
                module.requires_grad_(True)
        self.set_semantic_enabled(True)
        self.router.active_noise = 0.0

    def enable_teacher_parameters(self) -> None:
        """Train only the common M2 Token Router and specialists before branching."""

        self.condition_encoder.requires_grad_(False)
        for projection in (
            self.router.task_projection,
            self.router.concept_projection,
            self.router.modality_projection,
            self.router.visual_projection,
        ):
            projection.requires_grad_(False)
        self.router.token_norm.requires_grad_(True)
        self.router.token_projection.requires_grad_(True)
        self.specialists.requires_grad_(True)
        self.set_semantic_enabled(False)


__all__ = [
    "Revision3ConfidenceGate",
    "Revision3SemanticMoEConfig",
    "Revision3SemanticSparseMoE",
    "router_kl_divergence",
]
