import torch

from agrimoe.data import Stage2Batch
from agrimoe.models.language.expert_feature_visual_summary import (
    ExpertFeatureVisualSummary,
    atomic_expert_features,
)


def batch() -> Stage2Batch:
    return Stage2Batch(
        visual_tokens=torch.randn(2, 4, 256),
        visual_mask=torch.ones(2, 4, dtype=torch.bool),
        modality_ids=torch.zeros(2, 4, dtype=torch.long),
        task_ids=torch.tensor([0, 1]),
        task_mask=torch.ones(2, dtype=torch.bool),
        task_descriptions=(None, None),
        concept_targets=torch.zeros(2, 3),
        concept_mask=torch.zeros(2, 3, dtype=torch.bool),
        text_embeddings=None,
        text_mask=torch.zeros(2, dtype=torch.bool),
        sample_ids=("a", "b"),
        pair_ids=(None, None),
        vocabulary_version="test",
        token_type_ids=torch.tensor([[0, 0, 1, 1], [0, 0, 0, 0]]),
    )


def predictions() -> dict[str, torch.Tensor]:
    query_tokens = torch.randn(2, 5, 128)
    query_mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )
    return {
        "visual_anchor": torch.randn(2, 128),
        "pooled_query": torch.randn(2, 128),
        "query_tokens": query_tokens,
        "query_mask": query_mask,
    }


def test_atomic_features_zero_fill_missing_band_tokens() -> None:
    features, availability = atomic_expert_features(batch(), predictions())

    assert availability["visual_band_mean"].tolist() == [True, False]
    assert torch.count_nonzero(features["visual_band_mean"][1]) == 0
    assert features["visual_spatial_mean"].shape == (2, 256)
    assert features["query_std"].shape == (2, 128)


def test_zero_initialized_summary_preserves_parent_and_receives_gradient() -> None:
    module = ExpertFeatureVisualSummary()
    stage2_batch = batch()
    output = predictions()

    summary = module(stage2_batch, output)
    assert torch.equal(summary, output["pooled_query"])

    summary.square().mean().backward()
    assert module.output_projection.weight.grad is not None
    assert module.output_projection.weight.grad.abs().sum() > 0
