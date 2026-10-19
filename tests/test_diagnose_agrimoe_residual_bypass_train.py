import torch
from dataclasses import replace
from agrimoe.models.moe.semantic_revision2 import (
    Revision2SemanticMoEConfig,
    Revision2SemanticRouter,
    Revision2ConditionBranches,
)


def test_bypass_zeroes_all_expert_weights_without_changing_router_parameters():
    config = Revision2SemanticMoEConfig(
        hidden_size=2,
        num_tasks=6,
        num_concepts=8,
        num_modalities=3,
        condition_dim=4,
        visual_feature_dim=2,
        num_specialists=4,
        top_k=2,
        capacity_factor=2,
        router_noise=0,
    )
    router = Revision2SemanticRouter(config).eval()
    before = {n: p.detach().clone() for n, p in router.named_parameters()}
    branches = Revision2ConditionBranches(
        **{k: torch.zeros(2, 4) for k in ("task", "concept", "modality", "visual")}
    )
    router.zero_specialist_routes(set(range(4)))
    with torch.no_grad():
        _, weights, _ = router(
            torch.ones(2, 1, 2),
            branches,
            torch.zeros(2, 1, dtype=torch.long),
            torch.ones(2, 1, dtype=torch.bool),
        )
    assert weights.count_nonzero() == 0
    assert all(torch.equal(p, before[n]) for n, p in router.named_parameters())
