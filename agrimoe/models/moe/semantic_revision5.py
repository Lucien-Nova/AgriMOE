"""Explicit modality-conditioned routing for Stage 3 Revision 5."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .semantic import SemanticRouterContext
from .semantic_revision2 import Revision2ConditionBranches, Revision2ConditionEncoder
from .semantic_revision4 import (
    Revision4ConditionEncoder,
    Revision4SemanticMoEConfig,
    Revision4SemanticSparseMoE,
)


@dataclass(frozen=True)
class Revision5SemanticMoEConfig(Revision4SemanticMoEConfig):
    """Add one pre-registered spectral anchor to the safe R4 Router."""

    spectral_expert_index: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.spectral_expert_index < self.num_specialists:
            raise ValueError("spectral_expert_index is outside the specialist range")
        if not self.use_modality_condition or self.max_modality_scale <= 0:
            raise ValueError("Revision 5 requires a non-zero modality condition branch")


class Revision5ConditionEncoder(Revision4ConditionEncoder):
    """Expose modality metadata while preserving the frozen R4 semantic branches."""

    def __init__(self, config: Revision5SemanticMoEConfig) -> None:
        super().__init__(config)
        self.modality_enabled = True

    def set_modality_enabled(self, enabled: bool) -> None:
        """Enable the R5 branch or recover the exact R4 parent routing topology."""

        self.modality_enabled = enabled

    def forward(self, context: SemanticRouterContext) -> Revision2ConditionBranches:
        # Calling the R2 implementation directly avoids R3's deliberate modality zeroing.
        branches = Revision2ConditionEncoder.forward(self, context)
        confidence = self.confidence_gate(branches)
        self.last_confidence = confidence.detach()
        modality = branches.modality
        if not self.modality_enabled:
            modality = torch.zeros_like(modality)
        # The new modality signal bypasses the low-amplitude R4 confidence gate. Existing
        # Task/Concept/Visual behavior remains checkpoint-compatible with the R4 parent.
        return Revision2ConditionBranches(
            task=branches.task * confidence,
            concept=branches.concept * confidence,
            modality=modality,
            visual=branches.visual * confidence,
        )


class Revision5SemanticSparseMoE(Revision4SemanticSparseMoE):
    """Train only explicit modality routing around a frozen R4 semantic MoE."""

    config: Revision5SemanticMoEConfig

    def __init__(self, dense_ffn: torch.nn.Module, config: Revision5SemanticMoEConfig) -> None:
        super().__init__(dense_ffn, config)
        self.config = config
        self.condition_encoder = Revision5ConditionEncoder(config)

    def set_modality_enabled(self, enabled: bool) -> None:
        self.condition_encoder.set_modality_enabled(enabled)

    def enable_spectral_parameters(self) -> None:
        """Unfreeze exactly the pre-registered modality branch and no expert weights."""

        self.requires_grad_(False)
        for module in (
            self.condition_encoder.modality_embedding,
            self.condition_encoder.modality_norm,
            self.router.modality_projection,
        ):
            module.requires_grad_(True)
        self.set_semantic_enabled(True)
        self.set_modality_enabled(True)
        self.router.active_noise = 0.0

    def spectral_state_dict(self) -> dict[str, torch.Tensor]:
        """Return the complete R5 overlay needed on top of one frozen R4 parent."""

        prefixes = (
            "condition_encoder.modality_embedding.",
            "condition_encoder.modality_norm.",
            "router.modality_projection.",
        )
        return {
            name: tensor.detach().cpu()
            for name, tensor in self.state_dict().items()
            if name.startswith(prefixes)
        }


__all__ = [
    "Revision5ConditionEncoder",
    "Revision5SemanticMoEConfig",
    "Revision5SemanticSparseMoE",
]
