import copy

import pytest
import torch

from scripts.evaluate_w24_v7_bigearthnet_expert_features import (
    FEATURE_NAMES,
    extract_atomic_features,
    masked_mean,
    validate_data_boundary,
)


def test_masked_mean_uses_only_valid_tokens() -> None:
    values = torch.tensor([[[1.0, 3.0], [5.0, 7.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(masked_mean(values, mask), torch.tensor([[3.0, 5.0]]))


def test_atomic_features_separate_spatial_and_band_tokens() -> None:
    visual = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [9.0, 10.0]],
            [[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]],
        ]
    )
    visual_mask = torch.ones(2, 3, dtype=torch.bool)
    token_types = torch.tensor([[0, 0, 1], [0, 1, 1]])
    query_tokens = torch.tensor(
        [[[1.0, 3.0], [5.0, 7.0]], [[2.0, 4.0], [6.0, 8.0]]]
    )
    query_output = {
        "visual_anchor": torch.ones(2, 2),
        "pooled_query": torch.full((2, 2), 2.0),
        "query_tokens": query_tokens,
        "query_mask": torch.ones(2, 2, dtype=torch.bool),
    }
    features = extract_atomic_features(visual, visual_mask, token_types, query_output)
    assert tuple(features) == FEATURE_NAMES
    assert torch.equal(features["visual_spatial_mean"][0], torch.tensor([2.0, 3.0]))
    assert torch.equal(features["visual_band_mean"][0], torch.tensor([9.0, 10.0]))
    assert torch.equal(features["query_mean"][0], torch.tensor([3.0, 5.0]))
    assert torch.equal(features["query_std"][0], torch.tensor([2.0, 2.0]))


def test_atomic_features_require_band_tokens_for_every_sample() -> None:
    visual = torch.randn(2, 2, 3)
    query_output = {
        "visual_anchor": torch.randn(2, 3),
        "pooled_query": torch.randn(2, 3),
        "query_tokens": torch.randn(2, 2, 3),
        "query_mask": torch.ones(2, 2, dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="one valid value"):
        extract_atomic_features(
            visual,
            torch.ones(2, 2, dtype=torch.bool),
            torch.tensor([[0, 1], [0, 0]]),
            query_output,
        )


def test_train_only_boundary_rejects_development_and_test() -> None:
    protocol = {
        "data_boundary": {
            "allowed_splits": ["train"],
            "formal_evaluation_authorized": False,
            "formal_or_test_forwards": 0,
            "model_parameter_updates": 0,
        }
    }
    validate_data_boundary(protocol, "train")
    with pytest.raises(PermissionError, match="fail closed"):
        validate_data_boundary(protocol, "development")
    changed = copy.deepcopy(protocol)
    changed["data_boundary"]["formal_evaluation_authorized"] = True
    with pytest.raises(PermissionError, match="fail closed"):
        validate_data_boundary(changed, "train")
