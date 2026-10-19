import copy

import pytest
import torch

from scripts.select_w24_v7_bigearthnet_expert_feature import (
    combine_features,
    select_candidate,
    validate_data_boundary,
)


def test_combine_features_preserves_registered_order() -> None:
    atomic = {
        "first": torch.tensor([[1.0], [2.0]]),
        "second": torch.tensor([[3.0, 4.0], [5.0, 6.0]]),
    }
    combined = combine_features(atomic, ["second", "first"])
    assert torch.equal(combined, torch.tensor([[3.0, 4.0, 1.0], [5.0, 6.0, 2.0]]))


def test_select_candidate_uses_macro_then_micro_then_name() -> None:
    results = {
        "zeta": {"metrics": {"macro_map": 0.5, "micro_map": 0.7}},
        "beta": {"metrics": {"macro_map": 0.6, "micro_map": 0.6}},
        "alpha": {"metrics": {"macro_map": 0.6, "micro_map": 0.6}},
    }
    assert select_candidate(results) == "alpha"


def test_selection_boundary_rejects_development_or_updates() -> None:
    protocol = {
        "data_boundary": {
            "allowed_source_split": "train",
            "development_features_allowed": False,
            "formal_evaluation_authorized": False,
            "formal_or_test_forwards": 0,
            "model_parameter_updates": 0,
        }
    }
    validate_data_boundary(protocol)
    for key, value in (
        ("development_features_allowed", True),
        ("formal_evaluation_authorized", True),
        ("formal_or_test_forwards", 1),
        ("model_parameter_updates", 1),
    ):
        changed = copy.deepcopy(protocol)
        changed["data_boundary"][key] = value
        with pytest.raises(PermissionError, match="fail closed"):
            validate_data_boundary(changed)
