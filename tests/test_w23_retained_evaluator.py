import pytest

from scripts.evaluate_uft_r2s_w23_retained import score, task_metrics


def test_retained_scorer_fixture_is_deterministic() -> None:
    predictions = ["healthy leaf", "diseased leaf"]
    references = ["healthy leaf", "diseased leaf"]

    report = score(predictions, references)

    assert report["exact_match"] == 1.0
    assert report["token_f1"] == pytest.approx(1.0)
    assert report["non_empty_rate"] == 1.0


def test_retained_task_scorer_keeps_task_boundaries() -> None:
    rows = [
        {"task": "plant_identification", "prediction": "maize", "reference": "maize"},
        {"task": "disease_identification", "prediction": "Disease: rust.", "reference": "rust"},
    ]

    report = task_metrics(rows, "prediction")

    assert set(report) == {"plant_identification", "disease_identification"}
    assert report["plant_identification"]["sample_count"] == 1
    assert report["disease_identification"]["sample_count"] == 1
