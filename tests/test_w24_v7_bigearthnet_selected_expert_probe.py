import copy

import pytest

from scripts.evaluate_w24_v7_bigearthnet_selected_expert_probe import (
    validate_data_boundary,
    validate_selected_feature,
)


def test_selected_feature_matches_train_selection() -> None:
    names = ["visual_spatial_mean", "visual_band_mean"]
    protocol = {
        "selected_candidate": "all_atomic",
        "selected_feature_names": names,
        "selected_feature_dim": 512,
    }
    selection = {
        "selected_candidate": "all_atomic",
        "candidates": {
            "all_atomic": {"feature_names": names, "feature_dim": 512}
        },
    }
    validate_selected_feature(protocol, selection)
    selection["selected_candidate"] = "spatial"
    with pytest.raises(ValueError, match="differs"):
        validate_selected_feature(protocol, selection)


def test_selected_probe_boundary_rejects_test_or_updates() -> None:
    protocol = {
        "data_boundary": {
            "allowed_fit_split": "train",
            "allowed_score_split": "development",
            "formal_evaluation_authorized": False,
            "formal_or_test_forwards": 0,
            "model_parameter_updates": 0,
            "new_visual_forwards": 0,
        }
    }
    validate_data_boundary(protocol)
    for key, value in (
        ("allowed_score_split", "test"),
        ("formal_evaluation_authorized", True),
        ("formal_or_test_forwards", 1),
        ("model_parameter_updates", 1),
        ("new_visual_forwards", 1),
    ):
        changed = copy.deepcopy(protocol)
        changed["data_boundary"][key] = value
        with pytest.raises(PermissionError, match="fail closed"):
            validate_data_boundary(changed)
