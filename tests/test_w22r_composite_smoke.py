from __future__ import annotations

import pytest

from scripts.run_uft_r2s_w22r_composite_smoke import score_rows, select_indices


def test_score_rows_reports_prediction_and_causal_metrics() -> None:
    rows = [
        {
            "prediction": "healthy leaf",
            "reference": "healthy leaf",
            "matched_loss": 1.0,
            "question_only_loss": 2.0,
            "same_task_shuffled_loss": 1.5,
            "blank_loss": 1.25,
        },
        {
            "prediction": "diseased leaf",
            "reference": "diseased leaf",
            "matched_loss": 0.5,
            "question_only_loss": 1.5,
            "same_task_shuffled_loss": 1.0,
            "blank_loss": 0.75,
        },
    ]

    report = score_rows(rows)

    assert report["count"] == 2
    assert report["exact_match"] == 1.0
    assert report["non_empty_rate"] == 1.0
    assert report["mean_matched_loss"] == pytest.approx(0.75)


def test_select_indices_is_partition_and_task_deterministic() -> None:
    payload = {
        "partitions": {"internal_validation": [0, 1, 2, 3]},
        "records": [
            {"dataset": "PlantExpertVQA-R2", "task": "health_assessment", "sample_id": "b"},
            {"dataset": "PlantExpertVQA-R2", "task": "health_assessment", "sample_id": "a"},
            {"dataset": "PlantExpertVQA-R2", "task": "plant_identification", "sample_id": "d"},
            {"dataset": "PlantExpertVQA-R2", "task": "plant_identification", "sample_id": "c"},
        ],
    }
    protocol = {
        "execution": {
            "partition": "internal_validation",
            "samples_per_dataset_task": 1,
            "expected_sample_count": 2,
        }
    }

    assert select_indices(payload, protocol) == [1, 3]
