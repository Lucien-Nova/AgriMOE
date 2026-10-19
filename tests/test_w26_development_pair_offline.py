import pytest

from scripts.evaluate_uft_r2s_w26_development_pair_offline import (
    parent_rows,
    validate_boundary,
)


def test_parent_rows_reconstruct_frozen_parent_predictions() -> None:
    result = {
        "paired_rows": [
            {
                "sample_id": "sample-1",
                "dataset": "dataset",
                "task_id": 2,
                "reference": "healthy",
                "parent_prediction": "healthy",
                "candidate_prediction": "diseased",
            }
        ]
    }

    assert parent_rows(result) == [
        {
            "sample_id": "sample-1",
            "dataset": "dataset",
            "task_id": 2,
            "reference": "healthy",
            "prediction": "healthy",
        }
    ]


def test_boundary_requires_zero_new_forwards_and_updates() -> None:
    protocol = {
        "data_boundary": {
            "allowed_partitions": ["development"],
            "development_forwards": 0,
            "formal_or_test_forwards": 0,
            "parameter_updates": 0,
            "selection_use": "report_only",
        }
    }
    validate_boundary(protocol)

    protocol["data_boundary"]["development_forwards"] = 1
    with pytest.raises(PermissionError, match="zero-forward"):
        validate_boundary(protocol)
