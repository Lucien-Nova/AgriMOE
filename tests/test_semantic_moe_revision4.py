from __future__ import annotations

import torch

from agrimoe.models.moe.semantic_revision2 import Revision2ConditionBranches
from agrimoe.models.moe.semantic_revision4 import (
    Revision4SemanticMoEConfig,
    Revision4SemanticRouter,
    router_jensen_shannon_divergence,
)


def _config() -> Revision4SemanticMoEConfig:
    return Revision4SemanticMoEConfig(
        hidden_size=8,
        num_tasks=6,
        num_concepts=4,
        num_modalities=3,
        condition_dim=4,
        num_specialists=4,
        top_k=2,
        capacity_factor=2.0,
        router_noise=0.0,
        initialization_noise=0.0,
        balance_weight=0.01,
        z_loss_weight=0.0,
        modality_mi_weight=0.0,
        specialist_adapter_rank=2,
        use_task_condition=True,
        use_concept_condition=True,
        use_modality_condition=False,
        use_visual_condition=True,
        visual_feature_dim=4,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=1.0,
        router_freeze_fraction=1.0,
        max_task_scale=0.5,
        max_concept_scale=0.5,
        max_modality_scale=0.0,
        max_visual_scale=0.5,
        semantic_start_fraction=0.0,
        semantic_ramp_fraction=1.0,
        freeze_token_router_after_semantic_start=False,
        task_mi_weight=0.001,
        confidence_bias=-4.0,
        router_kl_weight=0.05,
        disagreement_coefficient=4.0,
    )


def test_router_jensen_shannon_is_zero_only_for_equal_routes() -> None:
    teacher = torch.tensor([[[0.7, 0.2, 0.05, 0.05]]])
    equal = router_jensen_shannon_divergence(teacher, teacher)
    shifted = router_jensen_shannon_divergence(
        teacher, torch.tensor([[[0.05, 0.05, 0.2, 0.7]]])
    )
    assert torch.allclose(equal, torch.zeros_like(equal), atol=1e-7)
    assert shifted.item() > 0


def test_revision4_router_keeps_top2_and_applies_bounded_fallback() -> None:
    router = Revision4SemanticRouter(_config())
    router.set_semantic_progress(1.0)
    with torch.no_grad():
        router.task_projection.weight.fill_(2.0)
        router.task_projection.bias.copy_(torch.tensor([2.0, 1.0, -1.0, -2.0]))
    hidden = torch.randn(2, 3, 8)
    branches = Revision2ConditionBranches(
        task=torch.ones(2, 4),
        concept=torch.zeros(2, 4),
        modality=torch.zeros(2, 4),
        visual=torch.zeros(2, 4),
    )
    indices, weights, _ = router(
        hidden,
        branches,
        torch.zeros(2, 5, dtype=torch.long),
        torch.ones(2, 5, dtype=torch.bool),
    )
    assert indices.shape == (2, 3, 2)
    assert weights.shape == (2, 3, 2)
    assert router.last_route_disagreement is not None
    assert router.last_disagreement_fallback is not None
    assert (router.last_route_disagreement >= 0).all()
    assert (router.last_disagreement_fallback > 0).all()
    assert (router.last_disagreement_fallback <= 1).all()
