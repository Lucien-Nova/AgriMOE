"""Tiny CPU router correctness evidence; no LLM or dataset execution."""
from dataclasses import replace
import torch
from agrimoe.models.moe.semantic_revision2 import (
    Revision2SemanticMoEConfig,
    Revision2SemanticRouter,
    Revision2ConditionBranches,
)


def route(factor, batch):
    config = Revision2SemanticMoEConfig(
        hidden_size=2,
        num_tasks=6,
        num_concepts=8,
        num_modalities=3,
        condition_dim=4,
        visual_feature_dim=2,
        num_specialists=4,
        top_k=2,
        capacity_factor=factor,
        router_noise=0,
    )
    router = Revision2SemanticRouter(config).eval()
    branches = Revision2ConditionBranches(
        **{key: torch.zeros(batch, 4) for key in ("task", "concept", "modality", "visual")}
    )
    with torch.no_grad():
        _, weights, diagnostics = router(
            torch.ones(batch, 1, 2),
            branches,
            torch.zeros(batch, 1, dtype=torch.long),
            torch.ones(batch, 1, dtype=torch.bool),
        )
    return weights, diagnostics


def test_legacy_eval_capacity_is_batch_dependent_even_without_noise():
    single, one = route(1.25, 1)
    batched, four = route(1.25, 4)
    assert one.dropped_fraction.item() == 0
    assert four.dropped_fraction.item() == 0.25
    assert (batched.sum(-1) == 0).sum().item() == 1
    assert not torch.equal(batched, single.expand_as(batched))


def test_factor_experts_over_topk_keeps_all_eval_routes():
    single, one = route(4 / 2, 1)
    batched, four = route(4 / 2, 4)
    assert one.dropped_fraction.item() == four.dropped_fraction.item() == 0
    assert torch.equal(batched, single.expand_as(batched))
