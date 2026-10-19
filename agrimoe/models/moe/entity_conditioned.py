"""Router-only predicted entity conditioning for the frozen unified AgriMoE."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

import torch

from agrimoe.data import Stage2Batch

from .qwen_revision5 import QwenRevision5MoEController
from .semantic import SemanticRouterContext


class EntityConditionedQwenRevision5MoEController(QwenRevision5MoEController):
    """Reuse installed R5/R6 layers while overriding only Router concept context."""

    def __init__(self, layers: list, layer_indices: tuple[int, ...]) -> None:
        super().__init__(layers, layer_indices)
        self._entity_concept_override: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

    @classmethod
    def from_parent(
        cls, parent: QwenRevision5MoEController
    ) -> EntityConditionedQwenRevision5MoEController:
        """Wrap an installed controller without reinstalling or copying MoE layers."""

        if not isinstance(parent, QwenRevision5MoEController):
            raise TypeError("entity conditioning requires a Revision 5/6 MoE controller")
        controller = cls(parent.layers, parent.layer_indices)
        controller.router_locked = parent.router_locked
        if hasattr(parent, "_revision5_parent_state"):
            controller._revision5_parent_state = parent._revision5_parent_state
        return controller

    @contextmanager
    def predicted_entity_concepts(
        self, concept_targets: torch.Tensor, concept_mask: torch.Tensor
    ) -> Iterator[None]:
        """Install one detached override for the next bridge forward or generation call."""

        if self._entity_concept_override is not None:
            raise RuntimeError("nested predicted entity Router overrides are not allowed")
        if concept_targets.ndim != 2 or concept_mask.shape != concept_targets.shape:
            raise ValueError("predicted concepts and mask must have shape [B, C]")
        if concept_mask.dtype != torch.bool or not torch.isfinite(concept_targets).all():
            raise ValueError("predicted entity concepts must be finite with a boolean mask")
        if (concept_targets < 0).any():
            raise ValueError("predicted entity concept weights must be non-negative")
        self._entity_concept_override = (
            concept_targets.detach(),
            concept_mask.detach(),
        )
        try:
            yield
        finally:
            self._entity_concept_override = None

    @contextmanager
    def soft_predicted_entity_concepts(
        self,
        concept_targets: torch.Tensor,
        concept_mask: torch.Tensor,
        concept_scale: torch.Tensor,
    ) -> Iterator[None]:
        """Install a differentiable Router override for a trainable posterior gate."""

        if self._entity_concept_override is not None:
            raise RuntimeError("nested predicted entity Router overrides are not allowed")
        if concept_targets.ndim != 2 or concept_mask.shape != concept_targets.shape:
            raise ValueError("soft predicted concepts must have shape [B, C]")
        if concept_mask.dtype != torch.bool or not torch.isfinite(concept_targets).all():
            raise ValueError("soft predicted entity concepts must be finite with a boolean mask")
        if (concept_targets < 0).any():
            raise ValueError("soft predicted entity concept weights must be non-negative")
        if concept_scale.shape != (len(concept_targets),):
            raise ValueError("soft concept scale must have shape [B]")
        if (concept_scale < 0).any() or not torch.isfinite(concept_scale).all():
            raise ValueError("soft concept scale must be finite and non-negative")
        # Do not detach: only the small external gate is differentiable in its runner;
        # the frozen Stage 2 posterior remains detached before it reaches this method.
        self._entity_concept_override = (concept_targets, concept_mask, concept_scale)
        try:
            yield
        finally:
            self._entity_concept_override = None

    def _context_from_batch(
        self, batch: Stage2Batch, visual_summary: torch.Tensor | None = None
    ) -> SemanticRouterContext:
        context = super()._context_from_batch(batch, visual_summary)
        if self._entity_concept_override is None:
            return context
        targets, mask = self._entity_concept_override[:2]
        scale = self._entity_concept_override[2] if len(self._entity_concept_override) == 3 else None
        if targets.shape != batch.concept_targets.shape:
            raise ValueError("predicted entity concepts differ from the batch vocabulary")
        if targets.device != batch.concept_targets.device:
            raise ValueError("predicted entity concepts and Stage2 batch must share a device")
        return replace(
            context,
            concept_targets=targets,
            concept_mask=mask,
            concept_scale=scale,
        )


def attach_entity_conditioned_controller(
    bridge: torch.nn.Module,
) -> EntityConditionedQwenRevision5MoEController:
    """Replace only the Python controller facade; all installed MoE tensors stay shared."""

    parent = getattr(bridge, "moe_controller", None)
    if isinstance(parent, EntityConditionedQwenRevision5MoEController):
        return parent
    controller = EntityConditionedQwenRevision5MoEController.from_parent(parent)
    bridge.moe_controller = controller
    return controller


__all__ = [
    "EntityConditionedQwenRevision5MoEController",
    "attach_entity_conditioned_controller",
]
