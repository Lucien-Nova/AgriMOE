import copy

import pytest
import torch

from scripts.evaluate_w24_v7_bigearthnet_enhanced_probe import (
    apply_zscore,
    build_head,
    fit_head,
    fit_zscore_stats,
    positive_weights,
    validate_data_boundary,
)


def test_zscore_statistics_are_fitted_on_train_features() -> None:
    features = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    mean, scale = fit_zscore_stats(features, 1e-6)
    normalized = apply_zscore(features, mean, scale)
    assert torch.allclose(normalized.mean(0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(normalized.std(0, unbiased=False), torch.ones(2), atol=1e-6)


def test_positive_weights_are_train_derived_and_capped() -> None:
    targets = torch.tensor([[1, 0], [0, 0], [0, 0], [0, 1]], dtype=torch.float32)
    assert torch.equal(positive_weights(targets, 2.0), torch.tensor([2.0, 2.0]))
    with pytest.raises(ValueError, match="positive and negative"):
        positive_weights(torch.tensor([[1, 0], [1, 0]]), 2.0)


def test_enhanced_heads_have_registered_output_shape() -> None:
    inputs = torch.randn(5, 4)
    assert build_head("linear", 4, 3, 0)(inputs).shape == (5, 3)
    assert build_head("mlp", 4, 3, 8)(inputs).shape == (5, 3)
    with pytest.raises(ValueError, match="unsupported"):
        build_head("unknown", 4, 3, 8)


def test_minibatch_head_fit_is_deterministic() -> None:
    features = torch.arange(96, dtype=torch.float32).reshape(24, 4)
    targets = torch.zeros(24, 3)
    targets[::2, 0] = 1
    targets[::3, 1] = 1
    targets[::4, 2] = 1
    config = {
        "normalization_epsilon": 1e-6,
        "hidden_dim": 8,
        "maximum_positive_weight": 5.0,
        "learning_rate": 0.01,
        "weight_decay": 0.0001,
        "betas": [0.9, 0.999],
        "batch_size": 5,
        "epochs": 2,
    }
    torch.manual_seed(17)
    first = fit_head("mlp", features, targets, config, 23, torch.device("cpu"))
    torch.manual_seed(17)
    second = fit_head("mlp", features, targets, config, 23, torch.device("cpu"))
    assert first[-1] == second[-1] == 10
    assert first[-2] == second[-2]
    for left, right in zip(first[0].state_dict().values(), second[0].state_dict().values()):
        assert torch.equal(left, right)


def test_data_boundary_rejects_test_or_model_updates() -> None:
    protocol = {
        "data_boundary": {
            "allowed_train_split": "train",
            "allowed_score_split": "development",
            "formal_evaluation_authorized": False,
            "formal_or_test_forwards": 0,
            "model_parameter_updates": 0,
            "new_visual_forwards": 0,
        }
    }
    validate_data_boundary(protocol)
    for key, value in (
        ("formal_evaluation_authorized", True),
        ("formal_or_test_forwards", 1),
        ("model_parameter_updates", 1),
        ("new_visual_forwards", 1),
    ):
        changed = copy.deepcopy(protocol)
        changed["data_boundary"][key] = value
        with pytest.raises(PermissionError, match="fail closed"):
            validate_data_boundary(changed)
