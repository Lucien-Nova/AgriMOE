"""Utilities for replacing the final Qwen FFNs with semantic sparse MoE layers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import torch
from torch import nn

from agrimoe.data import Stage2Batch

from .semantic import (
    SemanticMoEConfig,
    SemanticRouterContext,
    SemanticSparseMoE,
    modality_expert_mutual_information_loss,
)


class QwenSemanticMoEController:
    """Manage context and diagnostics for MoE layers installed inside Qwen."""

    def __init__(self, layers: list[SemanticSparseMoE], layer_indices: tuple[int, ...]) -> None:
        if not layers or len(layers) != len(layer_indices):
            raise ValueError("controller requires matching non-empty layers and indices")
        self.layers = layers
        self.layer_indices = layer_indices
        self.router_locked = False

    @classmethod
    def install(
        cls,
        language_model: nn.Module,
        config: SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> QwenSemanticMoEController:
        if not 0 < layer_fraction <= 1:
            raise ValueError("layer_fraction must be in (0, 1]")
        base_model = (
            language_model.get_base_model()
            if hasattr(language_model, "get_base_model")
            else language_model
        )
        decoder = getattr(base_model, "model", None)
        decoder_layers = getattr(decoder, "layers", None)
        if decoder_layers is None:
            raise TypeError("language model does not expose Qwen decoder layers at model.layers")
        replace_count = max(1, round(len(decoder_layers) * layer_fraction))
        first_index = len(decoder_layers) - replace_count
        installed: list[SemanticSparseMoE] = []
        indices = tuple(range(first_index, len(decoder_layers)))
        for index in indices:
            dense_ffn = decoder_layers[index].mlp
            if isinstance(dense_ffn, SemanticSparseMoE):
                raise ValueError(f"Qwen layer {index} is already a SemanticSparseMoE")
            moe_layer = SemanticSparseMoE(dense_ffn, config)
            reference_parameter = next(dense_ffn.parameters())
            # Qwen checkpoints are loaded directly as BF16. Newly constructed Router,
            # condition encoders and adapters default to FP32 unless explicitly aligned.
            # Moving without a dtype preserves copied Dense experts as BF16 while Router and
            # low-rank adapters remain FP32 trainables compatible with CUDA GradScaler.
            moe_layer.to(device=reference_parameter.device)
            decoder_layers[index].mlp = moe_layer
            installed.append(moe_layer)
        return cls(installed, indices)

    @staticmethod
    def _context_from_batch(
        batch: Stage2Batch, visual_summary: torch.Tensor | None = None
    ) -> SemanticRouterContext:
        return SemanticRouterContext(
            task_ids=batch.task_ids,
            task_mask=batch.task_mask,
            concept_targets=batch.concept_targets,
            concept_mask=batch.concept_mask,
            modality_ids=batch.modality_ids,
            visual_mask=batch.visual_mask,
            # The Router may consume visual content, but must not reshape upstream Stage 2 features.
            visual_summary=visual_summary.detach() if visual_summary is not None else None,
        )

    @contextmanager
    def route(
        self,
        batch: Stage2Batch,
        visual_summary: torch.Tensor | None = None,
        *,
        decoder_visual_summary: torch.Tensor | None = None,
        decoder_expert_features: torch.Tensor | None = None,
    ) -> Iterator[None]:
        context = self._context_from_batch(batch, visual_summary)
        if decoder_visual_summary is not None or decoder_expert_features is not None:
            context = replace(
                context,
                decoder_visual_summary=decoder_visual_summary,
                decoder_expert_features=decoder_expert_features,
            )
        for layer in self.layers:
            layer.set_context(context)
        try:
            yield
        finally:
            # Clearing references prevents one large Stage2 batch from being retained between
            # optimizer steps and makes accidental context-free LM calls fail loudly.
            for layer in self.layers:
                layer.set_context(None)

    def auxiliary_loss(self) -> torch.Tensor:
        return torch.stack([layer.auxiliary_loss() for layer in self.layers]).mean()

    def router_calibration_loss(
        self, batch: Stage2Batch
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Calibrate condition-only logits without backpropagating through the full LLM."""

        context = self._context_from_batch(batch)
        layer_losses = []
        mutual_information = []
        balance_losses = []
        for layer in self.layers:
            condition = layer.condition_encoder(context)
            router = layer.router
            batch_size = batch.task_ids.shape[0]
            zero_hidden = router.token_norm.weight.new_zeros(
                (batch_size, 1, layer.config.hidden_size)
            )
            normalized_hidden = (
                router.token_norm(zero_hidden)
                if layer.config.use_token_condition
                else zero_hidden
            )
            expanded_condition = condition.to(normalized_hidden.dtype)[:, None]
            logits = router.projection(
                torch.cat((normalized_hidden, expanded_condition), dim=-1)
            ).float()
            probabilities = logits.softmax(dim=-1)
            mi_loss, mi = modality_expert_mutual_information_loss(
                probabilities,
                context.modality_ids,
                context.visual_mask,
                layer.config.num_modalities,
            )
            marginal = probabilities.mean(dim=(0, 1))
            balance = (
                marginal
                * (marginal.clamp_min(1e-9) * layer.config.num_specialists).log()
            ).sum()
            z_loss = torch.logsumexp(logits, dim=-1).square().mean()
            layer_losses.append(
                layer.config.modality_mi_weight * mi_loss
                + layer.config.balance_weight * balance
                + layer.config.z_loss_weight * z_loss
            )
            mutual_information.append(mi)
            balance_losses.append(balance.detach())
        loss = torch.stack(layer_losses).mean()
        diagnostics = {
            "loss": float(loss.detach().cpu()),
            "modality_expert_mi": float(torch.stack(mutual_information).mean().cpu()),
            "balance_kl": float(torch.stack(balance_losses).mean().cpu()),
        }
        return loss, diagnostics

    def router_utility_distillation_loss(
        self,
        batch: Stage2Batch,
        utility_targets: torch.Tensor,
        visual_summary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Distill training-set expert utility into the condition-only Router."""

        batch_size = batch.task_ids.shape[0]
        num_specialists = self.layers[0].config.num_specialists
        valid_shapes = {
            (batch_size, num_specialists),
            (len(self.layers), batch_size, num_specialists),
        }
        if tuple(utility_targets.shape) not in valid_shapes:
            raise ValueError(
                "utility_targets must have shape [B, E] or [num_layers, B, E]"
            )
        if (utility_targets < 0).any():
            raise ValueError("utility_targets must be non-negative")
        normalized_targets = utility_targets / utility_targets.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-9)
        context = self._context_from_batch(batch, visual_summary)
        losses = []
        for layer_position, layer in enumerate(self.layers):
            if layer.config.use_token_condition:
                raise ValueError("utility distillation requires a condition-only Router")
            condition = layer.condition_encoder(context)
            router = layer.router
            zero_hidden = router.token_norm.weight.new_zeros(
                (batch_size, 1, layer.config.hidden_size)
            )
            logits = router.projection(
                torch.cat((zero_hidden, condition.to(zero_hidden.dtype)[:, None]), dim=-1)
            ).float()[:, 0]
            layer_targets = (
                normalized_targets[layer_position]
                if normalized_targets.ndim == 3
                else normalized_targets
            )
            losses.append(
                -(layer_targets.to(logits.dtype) * logits.log_softmax(dim=-1))
                .sum(dim=-1)
                .mean()
            )
        return torch.stack(losses).mean()

    def set_training_progress(self, progress: float) -> None:
        if not 0 <= progress <= 1:
            raise ValueError("training progress must be in [0, 1]")
        for layer in self.layers:
            if self.router_locked:
                for parameter in layer.router.token_norm.parameters():
                    parameter.requires_grad_(False)
                for parameter in layer.router.projection.parameters():
                    parameter.requires_grad_(False)
                for parameter in layer.condition_encoder.parameters():
                    parameter.requires_grad_(False)
                layer.router.active_noise = 0.0
                continue
            warmup = progress < layer.config.router_warmup_fraction
            frozen = progress >= layer.config.router_freeze_fraction
            for parameter in layer.router.projection.parameters():
                parameter.requires_grad_(not warmup and not frozen)
            for parameter in layer.condition_encoder.parameters():
                parameter.requires_grad_(not frozen)
            layer.router.active_noise = (
                layer.config.router_noise
                if progress < layer.config.router_noise_end_fraction and not frozen
                else 0.0
            )

    def set_router_locked(self, locked: bool = True) -> None:
        """Persistently freeze a calibrated Router across all later training progress updates."""

        self.router_locked = locked
        if locked:
            for layer in self.layers:
                for parameter in layer.router.token_norm.parameters():
                    parameter.requires_grad_(False)
                for parameter in layer.router.projection.parameters():
                    parameter.requires_grad_(False)
                for parameter in layer.condition_encoder.parameters():
                    parameter.requires_grad_(False)
                layer.router.active_noise = 0.0

    def reset_specialist_adapters(self) -> None:
        """Remove inherited expert roles while preserving a common trainable adapter basis."""

        with torch.no_grad():
            for layer in self.layers:
                input_weights = torch.stack(
                    [expert.adapter[0].weight.float() for expert in layer.specialists]
                )
                common_input = input_weights.mean(dim=0)
                for expert in layer.specialists:
                    expert.adapter[0].weight.copy_(
                        common_input.to(expert.adapter[0].weight.dtype)
                    )
                    expert.adapter[2].weight.zero_()

    @contextmanager
    def drop_specialists(self, indices: set[int]) -> Iterator[None]:
        for layer in self.layers:
            layer.router.disable_specialists(indices)
        try:
            yield
        finally:
            for layer in self.layers:
                layer.router.disable_specialists(set())

    @contextmanager
    def zero_specialist_routes(self, indices: set[int]) -> Iterator[None]:
        """Ablate selected expert contributions while preserving baseline Top-k assignments."""

        for layer in self.layers:
            layer.router.zero_specialist_routes(indices)
        try:
            yield
        finally:
            for layer in self.layers:
                layer.router.zero_specialist_routes(set())

    @contextmanager
    def zero_specialist_routes_in_layers(
        self, layer_positions: set[int], indices: set[int]
    ) -> Iterator[None]:
        """Ablate residual routes only in selected MoE depth positions."""

        if any(position < 0 or position >= len(self.layers) for position in layer_positions):
            raise ValueError("MoE layer position is outside the installed range")
        for position in layer_positions:
            self.layers[position].router.zero_specialist_routes(indices)
        try:
            yield
        finally:
            for position in layer_positions:
                self.layers[position].router.zero_specialist_routes(set())

    @contextmanager
    def random_routing(self) -> Iterator[None]:
        for layer in self.layers:
            layer.router.force_random = True
        try:
            yield
        finally:
            for layer in self.layers:
                layer.router.force_random = False

    @contextmanager
    def force_specialist_pair(self, first: int, second: int) -> Iterator[None]:
        """Force one equal-weight specialist pair in every replaced Qwen layer."""

        pair = (first, second)
        for layer in self.layers:
            layer.router.force_specialists(pair)
        try:
            yield
        finally:
            for layer in self.layers:
                layer.router.force_specialists(None)

    @contextmanager
    def force_specialist_pair_in_layers(
        self, layer_positions: set[int], first: int, second: int
    ) -> Iterator[None]:
        """Force an equal-weight pair only within selected MoE depth positions."""

        if any(position < 0 or position >= len(self.layers) for position in layer_positions):
            raise ValueError("MoE layer position is outside the installed range")
        for position in layer_positions:
            self.layers[position].router.force_specialists((first, second))
        try:
            yield
        finally:
            for position in layer_positions:
                self.layers[position].router.force_specialists(None)

    @contextmanager
    def swap_specialists(self, first: int, second: int) -> Iterator[None]:
        specialist_count = self.layers[0].config.num_specialists
        if first == second or min(first, second) < 0 or max(first, second) >= specialist_count:
            raise ValueError("swap indices must be distinct valid specialists")
        for layer in self.layers:
            layer.specialists[first], layer.specialists[second] = (
                layer.specialists[second],
                layer.specialists[first],
            )
        try:
            yield
        finally:
            for layer in self.layers:
                layer.specialists[first], layer.specialists[second] = (
                    layer.specialists[second],
                    layer.specialists[first],
                )

    def diagnostics(self) -> dict[str, Any]:
        records = []
        for index, layer in zip(self.layer_indices, self.layers):
            diagnostics = layer.last_diagnostics
            if diagnostics is None:
                continue
            records.append(
                {
                    "layer_index": index,
                    "expert_load": diagnostics.expert_load.cpu().tolist(),
                    "weighted_expert_load": diagnostics.weighted_expert_load.cpu().tolist(),
                    "mean_probability": diagnostics.mean_probability.cpu().tolist(),
                    "dropped_fraction": float(diagnostics.dropped_fraction.cpu()),
                    "per_sample_load": diagnostics.per_sample_load.cpu().tolist(),
                    "per_sample_weighted_load": (
                        diagnostics.per_sample_weighted_load.cpu().tolist()
                    ),
                    "balance_loss": float(diagnostics.balance_loss.detach().cpu()),
                    "z_loss": float(diagnostics.z_loss.detach().cpu()),
                    "modality_mi_loss": float(
                        diagnostics.modality_mi_loss.detach().cpu()
                    ),
                    "modality_expert_mi": float(
                        diagnostics.modality_expert_mi.cpu()
                    ),
                }
            )
        return {"moe_layer_count": len(self.layers), "layers": records}
