"""Independent-data safety routing for Stage 3 Revision 4."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .semantic import RouterDiagnostics, modality_expert_mutual_information_loss
from .semantic_revision2 import Revision2ConditionBranches, Revision2SemanticRouter
from .semantic_revision3 import (
    Revision3ConditionEncoder,
    Revision3SemanticMoEConfig,
    Revision3SemanticSparseMoE,
)


@dataclass(frozen=True)
class Revision4SemanticMoEConfig(Revision3SemanticMoEConfig):
    """Add a fixed disagreement penalty to the R3 confidence-gated residual."""

    disagreement_coefficient: float = 4.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.disagreement_coefficient <= 0:
            raise ValueError("disagreement_coefficient must be positive")


def router_jensen_shannon_divergence(
    teacher_probabilities: torch.Tensor,
    proposal_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Return bounded token-wise disagreement between two Router distributions."""

    if teacher_probabilities.shape != proposal_probabilities.shape:
        raise ValueError("Router distributions must have equal shape")
    if teacher_probabilities.ndim != 3:
        raise ValueError("Router distributions must have shape [B, S, E]")
    teacher = teacher_probabilities.clamp_min(1e-9)
    proposal = proposal_probabilities.clamp_min(1e-9)
    midpoint = 0.5 * (teacher + proposal)
    return 0.5 * (
        (teacher * (teacher.log() - midpoint.log())).sum(dim=-1)
        + (proposal * (proposal.log() - midpoint.log())).sum(dim=-1)
    )


class Revision4SemanticRouter(Revision2SemanticRouter):
    """Continuously suppress semantic logits when they disagree with the M2 Router."""

    config: Revision4SemanticMoEConfig

    def __init__(self, config: Revision4SemanticMoEConfig) -> None:
        super().__init__(config)
        self.config = config
        self.last_route_disagreement: torch.Tensor | None = None
        self.last_disagreement_fallback: torch.Tensor | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        branches: Revision2ConditionBranches,
        modality_ids: torch.Tensor,
        visual_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, RouterDiagnostics]:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError("hidden_states must have shape [B, S, hidden_size]")
        if (
            modality_ids.shape != visual_mask.shape
            or modality_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError("modality_ids and visual_mask must have shape [B, N]")

        router_dtype = self.token_norm.weight.dtype
        token_logits = self.token_projection(
            self.token_norm(hidden_states.to(router_dtype))
        ).float()
        semantic_logits = self._semantic_logits(branches).float()[:, None]

        # The proposal is inspected before fallback. The final route remains exactly Top-2,
        # while high Teacher–Student disagreement drives the residual continuously to zero.
        teacher_probabilities = token_logits.softmax(dim=-1)
        proposal_probabilities = (token_logits + semantic_logits).softmax(dim=-1)
        disagreement = router_jensen_shannon_divergence(
            teacher_probabilities, proposal_probabilities
        )
        fallback = torch.exp(
            -self.config.disagreement_coefficient * disagreement
        ).unsqueeze(-1)
        logits = token_logits + fallback * semantic_logits
        self.last_route_disagreement = disagreement.detach()
        self.last_disagreement_fallback = fallback.detach()

        if self.forced_specialists is not None:
            forced_logits = torch.full_like(logits, torch.finfo(logits.dtype).min)
            forced_logits[..., list(self.forced_specialists)] = 0.0
            logits = forced_logits
        elif self.force_random:
            logits = torch.rand_like(logits)
        elif self.training and self.active_noise > 0:
            logits = logits + torch.randn_like(logits) * self.active_noise
        if self.disabled_specialists:
            disabled = torch.tensor(
                sorted(self.disabled_specialists), device=logits.device, dtype=torch.long
            )
            logits[..., disabled] = torch.finfo(logits.dtype).min

        probabilities = logits.softmax(dim=-1)
        self.last_probabilities = probabilities
        top_probabilities, top_indices = probabilities.topk(self.config.top_k, dim=-1)
        flat_indices = top_indices.reshape(-1, self.config.top_k)
        flat_weights = top_probabilities.reshape(-1, self.config.top_k)
        token_count = flat_indices.shape[0]
        capacity = max(
            1,
            math.ceil(
                self.config.capacity_factor
                * token_count
                * self.config.top_k
                / self.config.num_specialists
            ),
        )

        keep_mask = torch.zeros_like(flat_weights, dtype=torch.bool)
        for expert_index in range(self.config.num_specialists):
            positions = (flat_indices == expert_index).nonzero(as_tuple=False)
            if positions.numel() == 0:
                continue
            scores = flat_weights[positions[:, 0], positions[:, 1]]
            selected = scores.topk(min(capacity, len(scores))).indices
            kept_positions = positions[selected]
            keep_mask[kept_positions[:, 0], kept_positions[:, 1]] = True

        routed_weights = flat_weights * keep_mask.to(flat_weights.dtype)
        routed_weights = routed_weights / routed_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-9)
        if self.zeroed_specialists:
            zeroed = torch.zeros_like(keep_mask)
            for expert_index in self.zeroed_specialists:
                zeroed |= flat_indices == expert_index
            routed_weights = routed_weights.masked_fill(zeroed, 0.0)

        assignment = torch.zeros(
            token_count,
            self.config.num_specialists,
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        assignment.scatter_add_(1, flat_indices, keep_mask.to(assignment.dtype))
        expert_load = assignment.sum(dim=0) / assignment.sum().clamp_min(1.0)
        per_sample_assignment = assignment.reshape(
            hidden_states.shape[0], hidden_states.shape[1], self.config.num_specialists
        ).sum(dim=1)
        per_sample_load = per_sample_assignment / per_sample_assignment.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)

        weighted_assignment = torch.zeros_like(assignment)
        weighted_assignment.scatter_add_(1, flat_indices, routed_weights)
        weighted_expert_load = weighted_assignment.sum(dim=0)
        weighted_expert_load = weighted_expert_load / weighted_expert_load.sum().clamp_min(
            1e-9
        )
        per_sample_weighted_assignment = weighted_assignment.reshape(
            hidden_states.shape[0], hidden_states.shape[1], self.config.num_specialists
        ).sum(dim=1)
        per_sample_weighted_load = per_sample_weighted_assignment / (
            per_sample_weighted_assignment.sum(dim=1, keepdim=True).clamp_min(1e-9)
        )

        mean_probability = probabilities.reshape(-1, self.config.num_specialists).mean(
            dim=0
        )
        balance_loss = self.config.num_specialists * (
            expert_load * mean_probability
        ).sum()
        z_loss = torch.logsumexp(logits, dim=-1).square().mean()
        modality_mi_loss, modality_expert_mi = modality_expert_mutual_information_loss(
            probabilities,
            modality_ids,
            visual_mask,
            self.config.num_modalities,
        )
        diagnostics = RouterDiagnostics(
            balance_loss=balance_loss,
            z_loss=z_loss,
            modality_mi_loss=modality_mi_loss,
            modality_expert_mi=modality_expert_mi.detach(),
            expert_load=expert_load.detach(),
            weighted_expert_load=weighted_expert_load.detach(),
            mean_probability=mean_probability.detach(),
            dropped_fraction=(~keep_mask).float().mean().detach(),
            per_sample_load=per_sample_load.detach(),
            per_sample_weighted_load=per_sample_weighted_load.detach(),
        )
        return top_indices, routed_weights.reshape_as(top_probabilities), diagnostics


class Revision4ConditionEncoder(Revision3ConditionEncoder):
    """Retain the registered Task, Concept, visual and confidence inputs."""


class Revision4SemanticSparseMoE(Revision3SemanticSparseMoE):
    """Use R4 disagreement fallback without changing sparse expert dispatch."""

    config: Revision4SemanticMoEConfig

    def __init__(self, dense_ffn: nn.Module, config: Revision4SemanticMoEConfig) -> None:
        super().__init__(dense_ffn, config)
        self.config = config
        self.condition_encoder = Revision4ConditionEncoder(config)
        self.router = Revision4SemanticRouter(config)
        self.router.set_semantic_progress(0.0)


__all__ = [
    "Revision4SemanticMoEConfig",
    "Revision4SemanticRouter",
    "Revision4SemanticSparseMoE",
    "router_jensen_shannon_divergence",
]
