"""Staged semantic residual routing for Stage 3 Revision 2."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .semantic import (
    RouterDiagnostics,
    SemanticMoEConfig,
    SemanticRouterContext,
    SpecialistExpert,
    modality_expert_mutual_information_loss,
)


@dataclass(frozen=True)
class Revision2SemanticMoEConfig(SemanticMoEConfig):
    """Add a delayed semantic residual to a pretrained token Router."""

    use_visual_condition: bool = True
    max_task_scale: float = 0.5
    max_concept_scale: float = 0.5
    max_modality_scale: float = 0.5
    max_visual_scale: float = 0.5
    semantic_start_fraction: float = 0.6
    semantic_ramp_fraction: float = 0.2
    freeze_token_router_after_semantic_start: bool = True
    task_mi_weight: float = 0.001

    def __post_init__(self) -> None:
        super().__post_init__()
        scales = (
            self.max_task_scale,
            self.max_concept_scale,
            self.max_modality_scale,
            self.max_visual_scale,
        )
        if min(scales) < 0:
            raise ValueError("semantic branch scales must be non-negative")
        if not 0 <= self.semantic_start_fraction < 1:
            raise ValueError("semantic_start_fraction must be in [0, 1)")
        if not 0 < self.semantic_ramp_fraction <= 1 - self.semantic_start_fraction:
            raise ValueError("semantic ramp must end no later than training completion")
        if self.task_mi_weight < 0:
            raise ValueError("task_mi_weight must be non-negative")
        if self.use_visual_condition and self.visual_feature_dim is None:
            raise ValueError("visual_feature_dim is required when visual routing is enabled")


@dataclass(frozen=True)
class Revision2ConditionBranches:
    """Keep semantic sources separate until their calibrated Router projections."""

    task: torch.Tensor
    concept: torch.Tensor
    modality: torch.Tensor
    visual: torch.Tensor


class Revision2ConditionEncoder(nn.Module):
    """Encode metadata and visual content without mixing unavailable branches."""

    def __init__(self, config: Revision2SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.task_embedding = nn.Embedding(config.num_tasks, config.condition_dim)
        self.concept_embedding = nn.Embedding(config.num_concepts, config.condition_dim)
        self.modality_embedding = nn.Embedding(config.num_modalities, config.condition_dim)
        self.task_norm = nn.LayerNorm(config.condition_dim)
        self.concept_norm = nn.LayerNorm(config.condition_dim)
        self.modality_norm = nn.LayerNorm(config.condition_dim)
        self.visual_projection: nn.Module | None = None
        if config.visual_feature_dim is not None:
            self.visual_projection = nn.Sequential(
                nn.LayerNorm(config.visual_feature_dim),
                nn.Linear(config.visual_feature_dim, config.condition_dim, bias=False),
                nn.LayerNorm(config.condition_dim),
            )
            # A zero output projection makes Revision 2 identical to token routing at start.
            nn.init.zeros_(self.visual_projection[1].weight)

    def forward(self, context: SemanticRouterContext) -> Revision2ConditionBranches:
        batch_size = context.task_ids.shape[0]
        if context.task_mask.shape != (batch_size,):
            raise ValueError("task_mask must have shape [B]")
        if context.concept_targets.shape != (batch_size, self.config.num_concepts):
            raise ValueError("concept_targets must have shape [B, num_concepts]")
        if context.concept_mask.shape != context.concept_targets.shape:
            raise ValueError("concept_mask must match concept_targets")
        if context.modality_ids.shape != context.visual_mask.shape:
            raise ValueError("modality_ids and visual_mask must have shape [B, N]")

        task = self.task_embedding(context.task_ids.clamp(min=0))
        task = self.task_norm(task) * context.task_mask[:, None].to(task.dtype)
        if not self.config.use_task_condition:
            task = torch.zeros_like(task)

        positive = context.concept_targets * context.concept_mask.to(
            context.concept_targets.dtype
        )
        positive = positive.to(self.concept_embedding.weight.dtype)
        concept = positive @ self.concept_embedding.weight
        concept_count = positive.sum(dim=1, keepdim=True)
        concept = concept / concept_count.clamp_min(1.0)
        concept = self.concept_norm(concept)
        # Keep the zero output for empty concepts while preserving gradients for a
        # differentiable posterior gate that starts from an empty concept vector.
        if not self.config.use_concept_condition:
            concept = torch.zeros_like(concept)
        if context.concept_scale is not None:
            if context.concept_scale.shape != (batch_size,):
                raise ValueError("concept_scale must have shape [B]")
            if (
                (context.concept_scale < 0).any()
                or not torch.isfinite(context.concept_scale).all()
            ):
                raise ValueError("concept_scale must be finite and non-negative")
            # Apply the posterior gate after normalization so zero is an exact Q0-R0 fallback.
            concept = concept * context.concept_scale[:, None].to(concept.dtype)

        modality_tokens = self.modality_embedding(context.modality_ids.clamp(min=0))
        modality_mask = context.visual_mask[:, :, None].to(modality_tokens.dtype)
        modality = (modality_tokens * modality_mask).sum(dim=1)
        modality_count = modality_mask.sum(dim=1)
        modality = modality / modality_count.clamp_min(1.0)
        modality = self.modality_norm(modality)
        modality = modality * (modality_count > 0).to(modality.dtype)
        if not self.config.use_modality_condition:
            modality = torch.zeros_like(modality)

        visual = torch.zeros_like(task)
        if self.config.use_visual_condition:
            if context.visual_summary is None or self.visual_projection is None:
                raise ValueError("visual_summary is required by Revision 2 visual routing")
            expected = (batch_size, self.config.visual_feature_dim)
            if context.visual_summary.shape != expected:
                raise ValueError(f"visual_summary must have shape {expected}")
            # The controller detaches visual_summary so Router loss cannot reshape Stage 2.
            visual = self.visual_projection(context.visual_summary.to(task.dtype))

        return Revision2ConditionBranches(
            task=task,
            concept=concept,
            modality=modality,
            visual=visual,
        )


def task_expert_mutual_information_loss(
    probabilities: torch.Tensor,
    task_ids: torch.Tensor,
    task_mask: torch.Tensor,
    num_tasks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximize task-expert dependence while remaining invariant to expert names."""

    if probabilities.ndim != 3:
        raise ValueError("probabilities must have shape [B, S, E]")
    if task_ids.shape != task_mask.shape or task_ids.shape != (probabilities.shape[0],):
        raise ValueError("task_ids and task_mask must have shape [B]")
    if task_mask.dtype != torch.bool:
        raise TypeError("task_mask must use torch.bool")
    if num_tasks <= 0:
        raise ValueError("num_tasks must be positive")

    valid = task_mask & (task_ids >= 0) & (task_ids < num_tasks)
    active_tasks = int(task_ids[valid].unique().numel())
    if active_tasks < 2:
        zero = probabilities.sum() * 0.0
        return zero, zero.detach()

    task_one_hot = torch.nn.functional.one_hot(
        task_ids.clamp(min=0, max=num_tasks - 1), num_classes=num_tasks
    ).to(probabilities.dtype)
    task_one_hot = task_one_hot * valid[:, None].to(probabilities.dtype)
    sample_expert = probabilities.mean(dim=1)
    joint = task_one_hot.transpose(0, 1) @ sample_expert
    joint = joint / joint.sum().clamp_min(1e-9)
    task_marginal = joint.sum(dim=1, keepdim=True)
    expert_marginal = joint.sum(dim=0, keepdim=True)
    positive = joint > 0
    mutual_information = torch.where(
        positive,
        joint
        * (
            joint.clamp_min(1e-9).log()
            - task_marginal.clamp_min(1e-9).log()
            - expert_marginal.clamp_min(1e-9).log()
        ),
        torch.zeros_like(joint),
    ).sum()
    normalizer = math.log(min(active_tasks, probabilities.shape[-1]))
    normalized_mi = mutual_information / max(normalizer, 1e-9)
    return 1.0 - normalized_mi, normalized_mi.detach()


class Revision2SemanticRouter(nn.Module):
    """Combine a stable token Router with delayed semantic residual logits."""

    def __init__(self, config: Revision2SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.token_norm = nn.LayerNorm(config.hidden_size)
        self.token_projection = nn.Linear(config.hidden_size, config.num_specialists)
        self.task_projection = nn.Linear(config.condition_dim, config.num_specialists)
        self.concept_projection = nn.Linear(config.condition_dim, config.num_specialists)
        self.modality_projection = nn.Linear(config.condition_dim, config.num_specialists)
        self.visual_projection = nn.Linear(config.condition_dim, config.num_specialists)
        for projection in self.projections:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.semantic_progress = 0.0
        self.disabled_specialists: set[int] = set()
        self.zeroed_specialists: set[int] = set()
        self.force_random = False
        self.forced_specialists: tuple[int, ...] | None = None
        self.active_noise = config.router_noise
        self.last_probabilities: torch.Tensor | None = None

    @property
    def projections(self) -> tuple[nn.Linear, ...]:
        return (
            self.token_projection,
            self.task_projection,
            self.concept_projection,
            self.modality_projection,
            self.visual_projection,
        )

    def set_semantic_progress(self, progress: float) -> None:
        if not 0 <= progress <= 1:
            raise ValueError("semantic progress must be in [0, 1]")
        self.semantic_progress = progress

    def disable_specialists(self, indices: set[int]) -> None:
        if any(index < 0 or index >= self.config.num_specialists for index in indices):
            raise ValueError("disabled specialist index is outside the configured range")
        if len(indices) == self.config.num_specialists:
            raise ValueError("at least one specialist must remain available")
        self.disabled_specialists = set(indices)

    def zero_specialist_routes(self, indices: set[int]) -> None:
        if any(index < 0 or index >= self.config.num_specialists for index in indices):
            raise ValueError("zeroed specialist index is outside the configured range")
        self.zeroed_specialists = set(indices)

    def force_specialists(self, indices: tuple[int, ...] | None) -> None:
        if indices is not None:
            if len(indices) != self.config.top_k or len(set(indices)) != len(indices):
                raise ValueError("forced specialists must contain top_k distinct indices")
            if min(indices) < 0 or max(indices) >= self.config.num_specialists:
                raise ValueError("forced specialist index is outside the configured range")
        self.forced_specialists = indices

    def _semantic_logits(self, branches: Revision2ConditionBranches) -> torch.Tensor:
        scale = self.semantic_progress
        return (
            self.config.max_task_scale * scale * self.task_projection(branches.task)
            + self.config.max_concept_scale
            * scale
            * self.concept_projection(branches.concept)
            + self.config.max_modality_scale
            * scale
            * self.modality_projection(branches.modality)
            + self.config.max_visual_scale
            * scale
            * self.visual_projection(branches.visual)
        )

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
        logits = token_logits + semantic_logits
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
        weighted_expert_load = weighted_expert_load / weighted_expert_load.sum().clamp_min(1e-9)
        per_sample_weighted_assignment = weighted_assignment.reshape(
            hidden_states.shape[0], hidden_states.shape[1], self.config.num_specialists
        ).sum(dim=1)
        per_sample_weighted_load = per_sample_weighted_assignment / (
            per_sample_weighted_assignment.sum(dim=1, keepdim=True).clamp_min(1e-9)
        )

        mean_probability = probabilities.reshape(-1, self.config.num_specialists).mean(dim=0)
        balance_loss = self.config.num_specialists * (expert_load * mean_probability).sum()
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


class Revision2SemanticSparseMoE(nn.Module):
    """Keep the dense FFN always active and add staged sparse residual experts."""

    def __init__(self, dense_ffn: nn.Module, config: Revision2SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.shared_expert = dense_ffn
        self.specialists = nn.ModuleList(
            SpecialistExpert(config.hidden_size, config.specialist_adapter_rank)
            for _ in range(config.num_specialists)
        )
        self.condition_encoder = Revision2ConditionEncoder(config)
        self.router = Revision2SemanticRouter(config)
        self.context: SemanticRouterContext | None = None
        self.last_diagnostics: RouterDiagnostics | None = None
        self.last_task_mi = torch.tensor(0.0)
        self._perturb_specialists(config.initialization_noise)

    def _perturb_specialists(self, noise: float) -> None:
        if noise <= 0:
            return
        with torch.no_grad():
            for expert in self.specialists:
                for parameter in expert.adapter[2].parameters():
                    if parameter.is_floating_point():
                        parameter.add_(torch.randn_like(parameter) * noise)

    def set_context(self, context: SemanticRouterContext | None) -> None:
        self.context = context

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.context is None:
            raise RuntimeError("Revision2SemanticSparseMoE requires router context")
        branches = self.condition_encoder(self.context)
        expert_indices, expert_weights, diagnostics = self.router(
            hidden_states,
            branches,
            self.context.modality_ids,
            self.context.visual_mask,
        )
        shared_output = self.shared_expert(hidden_states)
        specialist_output = torch.zeros_like(shared_output)
        flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_output = specialist_output.reshape(-1, specialist_output.shape[-1])
        flat_indices = expert_indices.reshape(-1, self.config.top_k)
        flat_weights = expert_weights.reshape(-1, self.config.top_k)
        for expert_index, expert in enumerate(self.specialists):
            token_positions, route_positions = (flat_indices == expert_index).nonzero(
                as_tuple=True
            )
            route_weights = flat_weights[token_positions, route_positions]
            active = route_weights > 0
            if not active.any():
                continue
            token_positions = token_positions[active]
            route_weights = route_weights[active]
            expert_output = expert(flat_hidden[token_positions])
            flat_output.index_add_(
                0,
                token_positions,
                expert_output * route_weights[:, None].to(expert_output.dtype),
            )
        self.last_diagnostics = diagnostics
        return shared_output + specialist_output

    def auxiliary_loss(self) -> torch.Tensor:
        if self.last_diagnostics is None or self.context is None:
            parameter = next(self.parameters())
            return parameter.sum() * 0.0
        task_mi_loss = self.last_diagnostics.balance_loss * 0.0
        task_mi = task_mi_loss.detach()
        if (
            self.config.task_mi_weight > 0
            and self.router.semantic_progress > 0
            and self.router.last_probabilities is not None
        ):
            task_mi_loss, task_mi = task_expert_mutual_information_loss(
                self.router.last_probabilities,
                self.context.task_ids,
                self.context.task_mask,
                self.config.num_tasks,
            )
        self.last_task_mi = task_mi
        return (
            self.config.balance_weight * self.last_diagnostics.balance_loss
            + self.config.z_loss_weight * self.last_diagnostics.z_loss
            + self.config.modality_mi_weight * self.last_diagnostics.modality_mi_loss
            + self.config.task_mi_weight * task_mi_loss
        )
