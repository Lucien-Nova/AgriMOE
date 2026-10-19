"""Qwen controller for Stage 3 Revision 2 routing."""

from __future__ import annotations

from typing import Any

from torch import nn

from .qwen import QwenSemanticMoEController
from .semantic_revision2 import (
    Revision2SemanticMoEConfig,
    Revision2SemanticSparseMoE,
)


class QwenRevision2MoEController(QwenSemanticMoEController):
    """Install and schedule the staged semantic residual Router."""

    @classmethod
    def install(
        cls,
        language_model: nn.Module,
        config: Revision2SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> QwenRevision2MoEController:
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
        installed = []
        indices = tuple(range(first_index, len(decoder_layers)))
        for index in indices:
            dense_ffn = decoder_layers[index].mlp
            if isinstance(dense_ffn, Revision2SemanticSparseMoE):
                raise ValueError(f"Qwen layer {index} already uses Revision 2 MoE")
            moe_layer = Revision2SemanticSparseMoE(dense_ffn, config)
            reference_parameter = next(dense_ffn.parameters())
            moe_layer.to(device=reference_parameter.device)
            decoder_layers[index].mlp = moe_layer
            installed.append(moe_layer)
        return cls(installed, indices)

    def set_training_progress(self, progress: float) -> None:
        if not 0 <= progress <= 1:
            raise ValueError("training progress must be in [0, 1]")
        for layer in self.layers:
            config = layer.config
            semantic_progress = max(
                0.0,
                min(
                    1.0,
                    (progress - config.semantic_start_fraction)
                    / config.semantic_ramp_fraction,
                ),
            )
            layer.router.set_semantic_progress(semantic_progress)
            warmup = progress < config.router_warmup_fraction
            frozen = progress >= config.router_freeze_fraction
            semantic_enabled = any(
                scale > 0
                for scale in (
                    config.max_task_scale,
                    config.max_concept_scale,
                    config.max_modality_scale,
                    config.max_visual_scale,
                )
            )
            freeze_token = (
                semantic_enabled
                and config.freeze_token_router_after_semantic_start
                and progress >= config.semantic_start_fraction
            )
            for parameter in layer.router.token_projection.parameters():
                parameter.requires_grad_(not warmup and not frozen and not freeze_token)
            for projection in (
                layer.router.task_projection,
                layer.router.concept_projection,
                layer.router.modality_projection,
                layer.router.visual_projection,
            ):
                for parameter in projection.parameters():
                    parameter.requires_grad_(not frozen)
            for parameter in layer.condition_encoder.parameters():
                parameter.requires_grad_(not frozen)
            # Router noise is useful during common expert warmup but destabilizes semantic roles.
            layer.router.active_noise = (
                config.router_noise
                if progress < config.semantic_start_fraction and not frozen
                else 0.0
            )

    def set_router_locked(self, locked: bool = True) -> None:
        self.router_locked = locked
        if not locked:
            return
        for layer in self.layers:
            for parameter in layer.router.parameters():
                parameter.requires_grad_(False)
            for parameter in layer.condition_encoder.parameters():
                parameter.requires_grad_(False)
            layer.router.active_noise = 0.0

    def diagnostics(self) -> dict[str, Any]:
        report = super().diagnostics()
        for record, layer in zip(report["layers"], self.layers):
            record["semantic_progress"] = layer.router.semantic_progress
            record["task_expert_mi_batch"] = float(layer.last_task_mi.cpu())
        return report
