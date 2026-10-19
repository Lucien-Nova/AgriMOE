from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w28_cross_fitted_prior_calibration as w28


def test_fold_assignment_is_stable_and_bounded() -> None:
    first = w28.fold_index("sample-one", 5)

    assert first == w28.fold_index("sample-one", 5)
    assert 0 <= first < 5
    with pytest.raises(ValueError, match="at least two"):
        w28.fold_index("sample-one", 1)


def test_weight_selection_uses_grid_order_for_ties() -> None:
    scores = {
        "0.0": {"one": 1.0, "two": 0.0},
        "0.5": {"one": 0.0, "two": 1.0},
        "majority": {"one": 0.0, "two": 0.0},
    }

    selected, means = w28.select_weight(
        ("one", "two"), scores, ("0.0", "0.5", "majority")
    )

    assert selected == "0.0"
    assert means == {"0.0": 0.5, "0.5": 0.5, "majority": 0.0}


def test_candidate_prediction_supports_prior_and_majority() -> None:
    row = {
        "train_candidates": ["rare", "common"],
        "candidate_scores": [0.0, -0.1],
    }

    assert w28.predict_with_weight(row, (1, 9), "0.0") == "rare"
    assert w28.predict_with_weight(row, (1, 9), "majority") == "common"
    assert w28.predict_with_weight(row, (1, 9), "0.5") == "common"


def test_boundary_fails_closed() -> None:
    protocol = {
        "data_boundary": {
            "allowed_partitions": ["development"],
            "model_forwards": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_evaluation_authorized": False,
        }
    }
    w28.validate_boundary(protocol)

    changed = deepcopy(protocol)
    changed["data_boundary"]["model_forwards"] = 1
    with pytest.raises(PermissionError, match="offline Development boundary"):
        w28.validate_boundary(changed)
