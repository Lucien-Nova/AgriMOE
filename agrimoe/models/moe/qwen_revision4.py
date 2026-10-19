"""Qwen controller for the Stage 3 Revision 4 safety Router."""

from __future__ import annotations

from typing import Any

from torch import nn

from .qwen_revision3 import QwenRevision3MoEController
from .semantic_revision4 import Revision4SemanticMoEConfig, Revision4SemanticSparseMoE


class QwenRevision4MoEController(QwenRevision3MoEController):
    """Install R4 layers while preserving R3 Teacher-routing controls."""

    layers: list[Revision4SemanticSparseMoE]

    @classmethod
    def install(
        cls,
        language_model: nn.Module,
        config: Revision4SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> QwenRevision4MoEController:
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
            raise TypeError("language model does not expose Qwen decoder layers")
        replace_count = max(1, round(len(decoder_layers) * layer_fraction))
        first_index = len(decoder_layers) - replace_count
        indices = tuple(range(first_index, len(decoder_layers)))
        installed = []
        for index in indices:
            dense_ffn = decoder_layers[index].mlp
            if isinstance(dense_ffn, Revision4SemanticSparseMoE):
                raise ValueError(f"Qwen layer {index} already uses Revision 4 MoE")
            moe_layer = Revision4SemanticSparseMoE(dense_ffn, config)
            reference_parameter = next(dense_ffn.parameters())
            moe_layer.to(device=reference_parameter.device)
            decoder_layers[index].mlp = moe_layer
            installed.append(moe_layer)
        return cls(installed, indices)

    def diagnostics(self) -> dict[str, Any]:
        report = super().diagnostics()
        for record, layer in zip(report["layers"], self.layers):
            disagreement = layer.router.last_route_disagreement
            fallback = layer.router.last_disagreement_fallback
            record["mean_route_disagreement"] = (
                float(disagreement.float().mean().cpu())
                if disagreement is not None
                else 0.0
            )
            record["mean_disagreement_fallback"] = (
                float(fallback.float().mean().cpu()) if fallback is not None else 1.0
            )
        return report


__all__ = ["QwenRevision4MoEController"]
