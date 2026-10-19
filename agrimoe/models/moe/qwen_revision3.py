"""Qwen controller for Stage 3 Revision 3 safe semantic fallback."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from .qwen import QwenSemanticMoEController
from .semantic_revision3 import (
    Revision3SemanticMoEConfig,
    Revision3SemanticSparseMoE,
)


class QwenRevision3MoEController(QwenSemanticMoEController):
    """Install R3 layers and switch one shared Qwen between Teacher and Student routes."""

    layers: list[Revision3SemanticSparseMoE]

    @classmethod
    def install(
        cls,
        language_model: nn.Module,
        config: Revision3SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> QwenRevision3MoEController:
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
        installed: list[Revision3SemanticSparseMoE] = []
        indices = tuple(range(first_index, len(decoder_layers)))
        for index in indices:
            dense_ffn = decoder_layers[index].mlp
            if isinstance(dense_ffn, Revision3SemanticSparseMoE):
                raise ValueError(f"Qwen layer {index} already uses Revision 3 MoE")
            moe_layer = Revision3SemanticSparseMoE(dense_ffn, config)
            reference_parameter = next(dense_ffn.parameters())
            moe_layer.to(device=reference_parameter.device)
            decoder_layers[index].mlp = moe_layer
            installed.append(moe_layer)
        return cls(installed, indices)

    def configure_teacher_training(self) -> None:
        """Configure the common M2 Teacher and B0 continuation parameter policy."""

        for layer in self.layers:
            layer.enable_teacher_parameters()
            layer.router.active_noise = layer.config.router_noise

    def configure_student_training(self) -> None:
        """Enable only R3 semantic parameters after the whole bridge is frozen."""

        for layer in self.layers:
            layer.enable_student_parameters()

    def set_training_progress(self, progress: float) -> None:
        if not 0 <= progress <= 1:
            raise ValueError("training progress must be in [0, 1]")
        # R3 uses a fixed one-epoch continuation; confidence, not an epoch schedule, controls
        # semantic amplitude. Student routing is deterministic while B0 retains common noise.
        for layer in self.layers:
            layer.router.active_noise = (
                0.0 if layer.semantic_enabled else layer.config.router_noise
            )

    @contextmanager
    def teacher_routing(self) -> Iterator[None]:
        """Temporarily disable semantics for an in-place no-grad Teacher forward."""

        previous = [layer.semantic_enabled for layer in self.layers]
        self.clear_teacher_routes()
        for layer in self.layers:
            layer.set_semantic_enabled(False)
            layer.router.active_noise = 0.0
        try:
            yield
        finally:
            for layer, enabled in zip(self.layers, previous):
                layer.set_semantic_enabled(enabled)
                layer.router.active_noise = 0.0

    def capture_teacher_routes(self) -> None:
        """Detach the Token Router distributions produced by the latest Teacher call."""

        for layer in self.layers:
            probabilities = layer.router.last_probabilities
            if probabilities is None:
                raise RuntimeError("Teacher forward did not produce Router probabilities")
            layer.set_teacher_probabilities(probabilities.detach().clone())

    def clear_teacher_routes(self) -> None:
        for layer in self.layers:
            layer.set_teacher_probabilities(None)

    def semantic_state_dict(self) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for position, layer in enumerate(self.layers):
            for name, tensor in layer.semantic_state_dict().items():
                state[f"layers.{position}.{name}"] = tensor
        return state

    def load_semantic_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        prefixes = tuple(f"layers.{position}." for position in range(len(self.layers)))
        if any(not name.startswith(prefixes) for name in state):
            raise ValueError("R3 semantic state contains an unknown layer prefix")
        for position, layer in enumerate(self.layers):
            prefix = f"layers.{position}."
            layer_state = {
                name[len(prefix) :]: tensor
                for name, tensor in state.items()
                if name.startswith(prefix)
            }
            layer.load_semantic_state_dict(layer_state)

    def diagnostics(self) -> dict[str, Any]:
        report = super().diagnostics()
        for record, layer in zip(report["layers"], self.layers):
            confidence = layer.condition_encoder.last_confidence
            record["semantic_enabled"] = layer.semantic_enabled
            record["mean_confidence"] = (
                float(confidence.float().mean().cpu()) if confidence is not None else 0.0
            )
            record["router_kl"] = float(layer.last_router_kl.detach().cpu())
            record["task_expert_mi_batch"] = float(layer.last_task_mi.cpu())
        return report


__all__ = ["QwenRevision3MoEController"]
