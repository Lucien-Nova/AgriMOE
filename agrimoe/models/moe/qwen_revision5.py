"""Qwen controller for Stage 3 Revision 5 spectral-aware routing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn

from .qwen_revision4 import QwenRevision4MoEController
from .semantic_revision5 import Revision5SemanticMoEConfig, Revision5SemanticSparseMoE


class QwenRevision5MoEController(QwenRevision4MoEController):
    """Install R5 layers and expose paired parent/student routing losses."""

    layers: list[Revision5SemanticSparseMoE]

    def revision6_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return disjoint E3-function and modality-Router parameter groups."""

        expert_index = self.layers[0].config.spectral_expert_index
        expert_parameters = []
        modality_parameters = []
        for layer in self.layers:
            expert_parameters.extend(layer.specialists[expert_index].parameters())
            for module in (
                layer.condition_encoder.modality_embedding,
                layer.condition_encoder.modality_norm,
                layer.router.modality_projection,
            ):
                modality_parameters.extend(module.parameters())
        return {"expert": expert_parameters, "modality": modality_parameters}

    def capture_revision5_parent_state(self) -> None:
        """Freeze an in-memory copy of every parameter Revision 6 may change."""

        groups = self.revision6_parameter_groups()
        parameters = groups["expert"] + groups["modality"]
        self._revision5_parent_state = [
            parameter.detach().clone() for parameter in parameters
        ]

    @contextmanager
    def revision5_parent_parameters(self) -> Iterator[None]:
        """Temporarily restore the exact R5 parent for Teacher distillation."""

        parent = getattr(self, "_revision5_parent_state", None)
        if parent is None:
            raise RuntimeError("Revision 5 parent state has not been captured")
        groups = self.revision6_parameter_groups()
        parameters = groups["expert"] + groups["modality"]
        current = [parameter.detach().clone() for parameter in parameters]
        with torch.no_grad():
            for parameter, value in zip(parameters, parent):
                parameter.copy_(value)
        try:
            yield
        finally:
            with torch.no_grad():
                for parameter, value in zip(parameters, current):
                    parameter.copy_(value)

    def configure_revision6_expert_binding(self) -> None:
        """Freeze the complete model-side MoE and train only the E3 residual Adapter."""

        for layer in self.layers:
            layer.requires_grad_(False)
            layer.specialists[layer.config.spectral_expert_index].requires_grad_(True)
            layer.set_semantic_enabled(True)
            layer.set_modality_enabled(True)
            layer.router.active_noise = 0.0

    def configure_revision6_router_calibration(self) -> None:
        """Freeze E3 after binding and reopen only the R5 modality branch."""

        self.configure_spectral_training()

    def revision6_parent_change_norms(self) -> dict[str, float]:
        """Report L2 changes from the captured R5 expert and modality parent tensors."""

        parent = getattr(self, "_revision5_parent_state", None)
        if parent is None:
            raise RuntimeError("Revision 5 parent state has not been captured")
        groups = self.revision6_parameter_groups()
        parameters = groups["expert"] + groups["modality"]
        split = len(groups["expert"])
        squared = [0.0, 0.0]
        for index, (parameter, reference) in enumerate(zip(parameters, parent)):
            group_index = 0 if index < split else 1
            squared[group_index] += float(
                (parameter.detach().float() - reference.float()).square().sum().cpu()
            )
        return {
            "expert_l2": squared[0] ** 0.5,
            "modality_l2": squared[1] ** 0.5,
        }

    @classmethod
    def install(
        cls,
        language_model: nn.Module,
        config: Revision5SemanticMoEConfig,
        *,
        layer_fraction: float = 1 / 3,
    ) -> QwenRevision5MoEController:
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
            if isinstance(dense_ffn, Revision5SemanticSparseMoE):
                raise ValueError(f"Qwen layer {index} already uses Revision 5 MoE")
            moe_layer = Revision5SemanticSparseMoE(dense_ffn, config)
            reference_parameter = next(dense_ffn.parameters())
            moe_layer.to(device=reference_parameter.device)
            decoder_layers[index].mlp = moe_layer
            installed.append(moe_layer)
        return cls(installed, indices)

    def configure_spectral_training(self) -> None:
        """Freeze the R4 parent and enable only explicit modality parameters."""

        for layer in self.layers:
            layer.enable_spectral_parameters()

    @contextmanager
    def parent_routing(self) -> Iterator[None]:
        """Disable only R5 modality logits for an exact in-place R4 route Teacher."""

        previous = [layer.condition_encoder.modality_enabled for layer in self.layers]
        self.clear_teacher_routes()
        for layer in self.layers:
            layer.set_modality_enabled(False)
            layer.router.active_noise = 0.0
        try:
            yield
        finally:
            for layer, enabled in zip(self.layers, previous):
                layer.set_modality_enabled(enabled)
                layer.router.active_noise = 0.0

    def rgb_route_distillation_loss(self, rgb_mask: torch.Tensor) -> torch.Tensor:
        """Compute KL(R4 || R5) only for RGB rehearsal and paired RGB samples."""

        if rgb_mask.ndim != 1 or rgb_mask.dtype != torch.bool:
            raise ValueError("rgb_mask must be a boolean vector")
        losses = []
        for layer in self.layers:
            teacher = layer.teacher_probabilities
            student = layer.router.last_probabilities
            if teacher is None or student is None:
                raise RuntimeError("parent and student routes must exist before route KD")
            if teacher.shape != student.shape or teacher.shape[0] != rgb_mask.shape[0]:
                raise ValueError("route tensors do not align with rgb_mask")
            selected_teacher = teacher[rgb_mask].detach().clamp_min(1e-9)
            selected_student = student[rgb_mask].clamp_min(1e-9)
            if selected_teacher.numel() == 0:
                raise ValueError("Revision 5 batch contains no RGB samples")
            losses.append(
                (
                    selected_teacher
                    * (selected_teacher.log() - selected_student.log())
                )
                .sum(dim=-1)
                .mean()
            )
        return torch.stack(losses).mean()

    def spectral_anchor_loss(self, spectral_mask: torch.Tensor) -> torch.Tensor:
        """Increase the fixed spectral expert probability for MSI/HSI samples."""

        if spectral_mask.ndim != 1 or spectral_mask.dtype != torch.bool:
            raise ValueError("spectral_mask must be a boolean vector")
        losses = []
        expert_index = self.layers[0].config.spectral_expert_index
        for layer in self.layers:
            probabilities = layer.router.last_probabilities
            if probabilities is None or probabilities.shape[0] != spectral_mask.shape[0]:
                raise RuntimeError("student routes do not align with spectral_mask")
            selected = probabilities[spectral_mask, :, expert_index]
            if selected.numel() == 0:
                raise ValueError("Revision 5 batch contains no spectral samples")
            losses.append(-selected.clamp_min(1e-9).log().mean())
        return torch.stack(losses).mean()

    def mean_anchor_probability(self, sample_mask: torch.Tensor) -> torch.Tensor:
        """Report the mean E3 probability over selected samples and installed layers."""

        expert_index = self.layers[0].config.spectral_expert_index
        values = []
        for layer in self.layers:
            probabilities = layer.router.last_probabilities
            if probabilities is None:
                raise RuntimeError("Router probabilities are unavailable")
            selected = probabilities[sample_mask, :, expert_index]
            if selected.numel() == 0:
                raise ValueError("sample_mask selects no samples")
            values.append(selected.mean())
        return torch.stack(values).mean()

    def diagnostics(self) -> dict[str, Any]:
        report = super().diagnostics()
        for record, layer in zip(report["layers"], self.layers):
            record["modality_enabled"] = layer.condition_encoder.modality_enabled
            record["spectral_expert_index"] = layer.config.spectral_expert_index
        return report


__all__ = ["QwenRevision5MoEController"]
