from __future__ import annotations

import pytest

from scripts import finalize_uft_r2s_w24_v7_earthvqa_offline as finalizer


def row(image: str, question: str, prediction: str = "2") -> dict[str, object]:
    return {
        "sample_id": image,
        "question_id": question,
        "dataset": "EarthVQA",
        "task_category": "Basic Counting",
        "answer_mode": "numeric",
        "prediction": prediction,
        "reference": "2",
        "valid_letters": [],
        "options": [],
    }


def test_question_level_scoring_accepts_shared_image_ids() -> None:
    rows = [row("2966.png", "q1"), row("2966.png", "q2")]
    converted = finalizer.scoring_rows(rows)
    assert [item["image_sample_id"] for item in converted] == [
        "2966.png",
        "2966.png",
    ]
    assert len({item["sample_id"] for item in converted}) == 2
    metrics = finalizer.question_level_metrics(rows)
    assert metrics["sample_count"] == 2
    assert metrics["micro"]["task_correct"] == 1.0


def test_question_level_scoring_rejects_duplicate_question_identity() -> None:
    with pytest.raises(ValueError, match="duplicate EarthVQA question identity"):
        finalizer.scoring_rows([row("2966.png", "q1"), row("2966.png", "q1")])
