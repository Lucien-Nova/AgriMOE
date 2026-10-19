"""Mixture-of-experts modules."""

from .entity_conditioned import (
    EntityConditionedQwenRevision5MoEController,
    attach_entity_conditioned_controller,
)
from .qwen import QwenSemanticMoEController
from .qwen25_vl_bridge import (
    AgriculturalBridgeContext,
    AgriculturalBridgeDiagnostics,
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
    Qwen25VLPatchMergerBridge,
    agricultural_bridge_context_from_stage2,
    install_qwen25_vl_patch_merger_bridge,
    qwen25_vl_merged_token_sample_ids,
    qwen25_vl_visual_module,
)
from .qwen25_vl_bridge_v2 import IdentityCenteredAgriculturalBridgeMoE
from .semantic import (
    RouterDiagnostics,
    SemanticMoEConfig,
    SemanticRouterContext,
    SemanticSparseMoE,
)

__all__ = [
    "AgriculturalBridgeContext",
    "AgriculturalBridgeDiagnostics",
    "AgriculturalBridgeMoE",
    "AgriculturalBridgeMoEConfig",
    "EntityConditionedQwenRevision5MoEController",
    "IdentityCenteredAgriculturalBridgeMoE",
    "Qwen25VLPatchMergerBridge",
    "RouterDiagnostics",
    "SemanticMoEConfig",
    "SemanticRouterContext",
    "SemanticSparseMoE",
    "QwenSemanticMoEController",
    "agricultural_bridge_context_from_stage2",
    "attach_entity_conditioned_controller",
    "install_qwen25_vl_patch_merger_bridge",
    "qwen25_vl_visual_module",
    "qwen25_vl_merged_token_sample_ids",
]
