"""Semantic-conditioned sparse MoE layers for agricultural language modeling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class SemanticMoEConfig:
    """Configuration shared by all replaced language-model FFN layers."""

    hidden_size: int
    num_tasks: int
    num_concepts: int
    num_modalities: int = 3
    condition_dim: int = 128
    num_specialists: int = 4
    top_k: int = 2
    capacity_factor: float = 1.25
    router_noise: float = 0.01
    initialization_noise: float = 1e-4
    balance_weight: float = 0.01
    z_loss_weight: float = 0.001
    modality_mi_weight: float = 0.0
    train_specialists: bool = False
    specialist_adapter_rank: int = 16
    use_task_condition: bool = True
    use_concept_condition: bool = True
    use_modality_condition: bool = True
    use_token_condition: bool = True
    visual_feature_dim: int | None = None
    router_warmup_fraction: float = 0.05
    router_noise_end_fraction: float = 0.85
    router_freeze_fraction: float = 1.0

    def __post_init__(self) -> None:
        integer_values = (
            self.hidden_size,
            self.num_tasks,
            self.num_concepts,
            self.num_modalities,
            self.condition_dim,
            self.num_specialists,
            self.top_k,
            self.specialist_adapter_rank,
        )
        if min(integer_values) <= 0:
            raise ValueError("all SemanticMoEConfig dimensions must be positive")
        if self.top_k > self.num_specialists:
            raise ValueError("top_k cannot exceed num_specialists")
        if self.visual_feature_dim is not None and self.visual_feature_dim <= 0:
            raise ValueError("visual_feature_dim must be positive when enabled")
        if self.capacity_factor <= 0 or min(
            self.balance_weight,
            self.z_loss_weight,
            self.modality_mi_weight,
        ) < 0:
            raise ValueError("capacity must be positive and loss weights non-negative")
        if not (
            0
            <= self.router_warmup_fraction
            < self.router_noise_end_fraction
            <= self.router_freeze_fraction
            <= 1
        ):
            raise ValueError(
                "router schedule must satisfy 0 <= warmup < noise_end <= freeze <= 1"
            )


@dataclass(frozen=True)
class SemanticRouterContext:
    """Per-sample conditions consumed by every MoE layer during one LM call."""

    task_ids: torch.Tensor
    task_mask: torch.Tensor
    concept_targets: torch.Tensor
    concept_mask: torch.Tensor
    modality_ids: torch.Tensor
    visual_mask: torch.Tensor
    visual_summary: torch.Tensor | None = None
    decoder_visual_summary: torch.Tensor | None = None
    decoder_expert_features: torch.Tensor | None = None
    concept_scale: torch.Tensor | None = None


@dataclass
class RouterDiagnostics:
    """Differentiable losses and detached routing statistics for one layer."""

    balance_loss: torch.Tensor
    z_loss: torch.Tensor
    modality_mi_loss: torch.Tensor
    modality_expert_mi: torch.Tensor
    expert_load: torch.Tensor
    weighted_expert_load: torch.Tensor
    mean_probability: torch.Tensor
    dropped_fraction: torch.Tensor
    per_sample_load: torch.Tensor
    per_sample_weighted_load: torch.Tensor


class SemanticConditionEncoder(nn.Module):
    """Encode task, concept and modality metadata into fixed-width conditions."""

    def __init__(self, config: SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.task_embedding = nn.Embedding(config.num_tasks, config.condition_dim)
        self.concept_embedding = nn.Embedding(config.num_concepts, config.condition_dim)
        self.modality_embedding = nn.Embedding(config.num_modalities, config.condition_dim)
        self.task_norm = nn.LayerNorm(config.condition_dim)
        self.concept_norm = nn.LayerNorm(config.condition_dim)
        self.modality_norm = nn.LayerNorm(config.condition_dim)
        self.visual_projection = None
        if config.visual_feature_dim is not None:
            self.visual_projection = nn.Sequential(
                nn.LayerNorm(config.visual_feature_dim),
                nn.Linear(config.visual_feature_dim, config.condition_dim, bias=False),
            )
            # Zero initialization preserves the exact pre-existing semantic Router at load time.
            nn.init.zeros_(self.visual_projection[1].weight)

    def forward(self, context: SemanticRouterContext) -> torch.Tensor:
        batch_size = context.task_ids.shape[0]
        if context.task_mask.shape != (batch_size,):
            raise ValueError("task_mask must have shape [B]")
        if context.concept_targets.shape != (batch_size, self.config.num_concepts):
            raise ValueError("concept_targets must have shape [B, num_concepts]")
        if context.concept_mask.shape != context.concept_targets.shape:
            raise ValueError("concept_mask must match concept_targets")
        if context.modality_ids.shape != context.visual_mask.shape:
            raise ValueError("modality_ids and visual_mask must have shape [B, N]")

        # Missing task IDs use a clamped lookup only and are zeroed by task_mask afterwards.
        task = self.task_embedding(context.task_ids.clamp(min=0))
        task = self.task_norm(task) * context.task_mask[:, None].to(task.dtype)
        if not self.config.use_task_condition:
            task = torch.zeros_like(task)

        # Positive multi-label concepts are averaged. An observed all-negative category remains
        # a valid zero vector instead of inventing an unknown disease or crop concept.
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
            if (context.concept_scale < 0).any() or not torch.isfinite(context.concept_scale).all():
                raise ValueError("concept_scale must be finite and non-negative")
            concept = concept * context.concept_scale[:, None].to(concept.dtype)

        valid_modality_ids = context.modality_ids.clamp(min=0)
        modality_tokens = self.modality_embedding(valid_modality_ids)
        modality_mask = context.visual_mask[:, :, None].to(modality_tokens.dtype)
        modality = (modality_tokens * modality_mask).sum(dim=1)
        modality_count = modality_mask.sum(dim=1)
        modality = modality / modality_count.clamp_min(1.0)
        modality = self.modality_norm(modality)
        modality = modality * (modality_count > 0).to(modality.dtype)
        if self.visual_projection is not None:
            if context.visual_summary is None:
                raise ValueError("visual_summary is required by the visual-conditioned Router")
            expected = (batch_size, self.config.visual_feature_dim)
            if context.visual_summary.shape != expected:
                raise ValueError(f"visual_summary must have shape {expected}")
            modality = modality + self.visual_projection(
                context.visual_summary.to(modality.dtype)
            )
        if not self.config.use_modality_condition:
            modality = torch.zeros_like(modality)
        return torch.cat((task, concept, modality), dim=-1)


def modality_expert_mutual_information_loss(
    probabilities: torch.Tensor,
    modality_ids: torch.Tensor,
    visual_mask: torch.Tensor,
    num_modalities: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a permutation-invariant loss that separates experts by visual modality.

    Router probabilities have shape ``[B, S, E]`` over language tokens. Visual modality IDs
    have shape ``[B, N]`` and are converted to a per-sample modality distribution, allowing the
    same objective to handle both single-modality and mixed-modality samples. Batches containing
    fewer than two observed modalities return zero because modality specialization is not
    identifiable in that case.
    """

    if probabilities.ndim != 3:
        raise ValueError("probabilities must have shape [B, S, E]")
    if modality_ids.shape != visual_mask.shape or modality_ids.shape[0] != probabilities.shape[0]:
        raise ValueError("modality_ids and visual_mask must have shape [B, N]")
    if visual_mask.dtype != torch.bool:
        raise TypeError("visual_mask must use torch.bool")
    if num_modalities <= 0:
        raise ValueError("num_modalities must be positive")

    valid_ids = modality_ids.clamp(min=0, max=num_modalities - 1)
    modality_one_hot = torch.nn.functional.one_hot(
        valid_ids, num_classes=num_modalities
    ).to(probabilities.dtype)
    modality_one_hot = modality_one_hot * visual_mask[..., None].to(probabilities.dtype)
    sample_modality = modality_one_hot.sum(dim=1)
    sample_modality = sample_modality / sample_modality.sum(dim=-1, keepdim=True).clamp_min(1.0)
    active_modalities = int((sample_modality.sum(dim=0) > 0).sum().item())
    if active_modalities < 2:
        zero = probabilities.sum() * 0.0
        return zero, zero.detach()

    # Average over language positions before forming the empirical modality/expert joint.
    sample_expert = probabilities.mean(dim=1)
    modality_expert = sample_modality.transpose(0, 1) @ sample_expert
    modality_expert = modality_expert / modality_expert.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-9)
    active_mask = modality_expert.sum(dim=1, keepdim=True) > 0
    # Match LIMoE's modality-MI definition: every observed modality receives equal prior mass,
    # even when rehearsal adds more RGB than MSI samples to a batch.
    joint = modality_expert * active_mask.to(modality_expert.dtype) / active_modalities
    modality_marginal = joint.sum(dim=1, keepdim=True)
    expert_marginal = joint.sum(dim=0, keepdim=True)
    positive = joint > 0
    mutual_information = torch.where(
        positive,
        joint
        * (
            joint.clamp_min(1e-9).log()
            - modality_marginal.clamp_min(1e-9).log()
            - expert_marginal.clamp_min(1e-9).log()
        ),
        torch.zeros_like(joint),
    ).sum()
    normalizer = math.log(min(active_modalities, probabilities.shape[-1]))
    normalized_mi = mutual_information / max(normalizer, 1e-9)
    # Minimizing 1-I(M;E) yields confident modality separation without naming expert indices.
    return 1.0 - normalized_mi, normalized_mi


class SpecialistExpert(nn.Module):
    """A low-rank specialization residual added to the always-on shared Dense FFN."""

    def __init__(
        self,
        hidden_size: int,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(hidden_size, adapter_rank, bias=False),
            nn.SiLU(),
            nn.Linear(adapter_rank, hidden_size, bias=False),
        )
        nn.init.normal_(self.adapter[0].weight, std=0.02)
        nn.init.zeros_(self.adapter[2].weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        adapter_dtype = self.adapter[0].weight.dtype
        return self.adapter(hidden_states.to(adapter_dtype)).to(hidden_states.dtype)


class SemanticRouter(nn.Module):
    """Route normalized token features with task, concept and modality conditions."""

    def __init__(self, config: SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.token_norm = nn.LayerNorm(config.hidden_size)
        router_input_dim = config.hidden_size + 3 * config.condition_dim
        self.projection = nn.Linear(router_input_dim, config.num_specialists)
        # Zero logits start from a uniform distribution and avoid immediate expert collapse.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.disabled_specialists: set[int] = set()
        self.zeroed_specialists: set[int] = set()
        self.force_random = False
        self.forced_specialists: tuple[int, ...] | None = None
        self.active_noise = config.router_noise

    def disable_specialists(self, indices: set[int]) -> None:
        if any(index < 0 or index >= self.config.num_specialists for index in indices):
            raise ValueError("disabled specialist index is outside the configured range")
        if len(indices) == self.config.num_specialists:
            raise ValueError("at least one specialist must remain available")
        self.disabled_specialists = set(indices)

    def zero_specialist_routes(self, indices: set[int]) -> None:
        """Zero selected routed outputs after Top-k selection without choosing replacements."""

        if any(index < 0 or index >= self.config.num_specialists for index in indices):
            raise ValueError("zeroed specialist index is outside the configured range")
        self.zeroed_specialists = set(indices)

    def force_specialists(self, indices: tuple[int, ...] | None) -> None:
        """Force an equal-weight Top-k set for controlled expert-combination diagnostics."""

        if indices is not None:
            if len(indices) != self.config.top_k or len(set(indices)) != len(indices):
                raise ValueError("forced specialists must contain top_k distinct indices")
            if min(indices) < 0 or max(indices) >= self.config.num_specialists:
                raise ValueError("forced specialist index is outside the configured range")
        self.forced_specialists = indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition: torch.Tensor,
        modality_ids: torch.Tensor,
        visual_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, RouterDiagnostics]:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError("hidden_states must have shape [B, S, hidden_size]")
        if condition.shape != (hidden_states.shape[0], 3 * self.config.condition_dim):
            raise ValueError("condition must have shape [B, 3 * condition_dim]")
        if (
            modality_ids.shape != visual_mask.shape
            or modality_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError("modality_ids and visual_mask must have shape [B, N]")

        router_dtype = self.token_norm.weight.dtype
        expanded_condition = condition.to(router_dtype)[:, None].expand(
            -1, hidden_states.shape[1], -1
        )
        # A condition-only Router gives every token in one sample the same immutable semantic
        # assignment. This is required when upstream LM/Query parameters continue to train.
        normalized_tokens = (
            self.token_norm(hidden_states.to(router_dtype))
            if self.config.use_token_condition
            else torch.zeros_like(hidden_states, dtype=router_dtype)
        )
        router_input = torch.cat(
            (normalized_tokens, expanded_condition), dim=-1
        )
        logits = self.projection(router_input).float()
        if self.forced_specialists is not None:
            # Equal logits isolate expert identity from Router confidence and preserve Top-k size.
            forced_logits = torch.full_like(logits, torch.finfo(logits.dtype).min)
            forced_logits[..., list(self.forced_specialists)] = 0.0
            logits = forced_logits
        elif self.force_random:
            if self.config.use_token_condition:
                logits = torch.rand_like(logits)
            else:
                # The random control must preserve the condition-only architecture's routing
                # granularity: sample-level random assignments are shared by all text tokens.
                sample_logits = torch.rand(
                    logits.shape[0],
                    1,
                    logits.shape[-1],
                    dtype=logits.dtype,
                    device=logits.device,
                )
                logits = sample_logits.expand(-1, logits.shape[1], -1)
        elif self.training and self.active_noise > 0:
            logits = logits + torch.randn_like(logits) * self.active_noise
        if self.disabled_specialists:
            disabled = torch.tensor(
                sorted(self.disabled_specialists), device=logits.device, dtype=torch.long
            )
            logits[..., disabled] = torch.finfo(logits.dtype).min
        probabilities = logits.softmax(dim=-1)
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
        if self.config.use_token_condition:
            keep_mask = torch.zeros_like(flat_weights, dtype=torch.bool)
            for expert_index in range(self.config.num_specialists):
                positions = (flat_indices == expert_index).nonzero(as_tuple=False)
                if positions.numel() == 0:
                    continue
                scores = flat_weights[positions[:, 0], positions[:, 1]]
                selected = scores.topk(min(capacity, len(scores))).indices
                kept_positions = positions[selected]
                keep_mask[kept_positions[:, 0], kept_positions[:, 1]] = True
        else:
            # Sample-level routing repeats one assignment across an entire sequence. Token-level
            # capacity would arbitrarily truncate that sequence and gives dispersed random routes
            # more residual compute than deterministic semantic routes. Top-k already fixes total
            # compute to B*S*k, so condition-only dispatch keeps every selected route.
            keep_mask = torch.ones_like(flat_weights, dtype=torch.bool)

        routed_weights = flat_weights * keep_mask.to(flat_weights.dtype)
        # Renormalize surviving Top-k weights. Tokens fully dropped by capacity retain zero
        # specialist weight and safely fall back to the always-on shared expert.
        routed_weights = routed_weights / routed_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        if self.zeroed_specialists:
            # Apply after baseline Top-k normalization. Remaining routes keep their original
            # contribution, so this intervention cannot hide damage through renormalization.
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
        # Top-k assignment counts treat a weak secondary route like the dominant route. Scatter
        # the actual post-capacity weights so expert identity reflects routed contribution mass.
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
        return (
            top_indices,
            routed_weights.reshape_as(top_probabilities),
            diagnostics,
        )


class SemanticSparseMoE(nn.Module):
    """Dense-compatible shared-plus-Top-k expert replacement for one FFN."""

    def __init__(self, dense_ffn: nn.Module, config: SemanticMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.shared_expert = dense_ffn
        self.specialists = nn.ModuleList(
            SpecialistExpert(
                config.hidden_size,
                config.specialist_adapter_rank,
            )
            for _ in range(config.num_specialists)
        )
        self.condition_encoder = SemanticConditionEncoder(config)
        self.router = SemanticRouter(config)
        self.context: SemanticRouterContext | None = None
        self.last_diagnostics: RouterDiagnostics | None = None
        self._perturb_specialists(config.initialization_noise)

    def _perturb_specialists(self, noise: float) -> None:
        if noise <= 0:
            return
        with torch.no_grad():
            for expert in self.specialists:
                # Independent low-rank output projections break exact expert symmetry without
                # perturbing the copied pretrained FFN weights.
                for parameter in expert.adapter[2].parameters():
                    if parameter.is_floating_point():
                        parameter.add_(torch.randn_like(parameter) * noise)

    def set_context(self, context: SemanticRouterContext | None) -> None:
        self.context = context

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.context is None:
            raise RuntimeError("SemanticSparseMoE requires router context before LM forward")
        condition = self.condition_encoder(self.context)
        expert_indices, expert_weights, diagnostics = self.router(
            hidden_states,
            condition,
            self.context.modality_ids,
            self.context.visual_mask,
        )
        shared_output = self.shared_expert(hidden_states)
        specialist_output = torch.zeros_like(shared_output)

        # Dispatch each selected route as a compact expert batch instead of evaluating every
        # expert for every token. This preserves sparse compute for long language sequences.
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

        # Specialists are residual-only. The pretrained shared FFN remains complete under normal
        # routing, capacity drops, and route-zero interventions, so ablations measure only learned
        # specialization rather than removal of generic language-model capacity.
        output = shared_output + specialist_output
        self.last_diagnostics = diagnostics
        return output

    def auxiliary_loss(self) -> torch.Tensor:
        if self.last_diagnostics is None:
            parameter = next(self.parameters())
            return parameter.sum() * 0.0
        return (
            self.config.balance_weight * self.last_diagnostics.balance_loss
            + self.config.z_loss_weight * self.last_diagnostics.z_loss
            + self.config.modality_mi_weight * self.last_diagnostics.modality_mi_loss
        )
