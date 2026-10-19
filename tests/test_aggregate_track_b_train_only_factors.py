"""Aggregation validates completion and label isolation before reading Train answers."""

import json
from pathlib import Path

import pytest

from agrimoe.data.stage4_cache import sha256_file
from scripts.aggregate_track_b_train_only_factors import score_subset, verify_raw
from scripts.audit_track_b_train_only_factors import CONDITIONS


def test_score_subset_uses_frozen_generation_and_short_metrics():
    rows = [
        {"sample_id": "a", "source_category": "Causal Reasoning"},
        {"sample_id": "b", "source_category": "General Health Assessment"},
    ]
    predictions = [
        {"sample_id": "a", "answer_mode": "generation", "prediction": "healthy tomato"},
        {"sample_id": "b", "answer_mode": "short", "prediction": "No"},
    ]
    result = score_subset(rows, predictions, {"a": "healthy tomato", "b": "Yes"})
    assert result["count"] == 2
    assert result["micro_task_correct"] == 0.5


def test_verify_raw_rejects_labels_or_changed_prediction_sha(tmp_path: Path):
    seed = 20260911
    d = tmp_path / f"seed_{seed}_n72"
    d.mkdir()
    sample_rows = [{"sample_id": f"s{i}", "answer_mode": "generation"} for i in range(72)]
    path = d / "predictions_reference_free.jsonl"
    rows = [
        {
            "condition": cond[0],
            "sample_id": row["sample_id"],
            "answer_mode": row["answer_mode"],
            "prediction": "green",
        }
        for cond in CONDITIONS
        for row in sample_rows
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (d / "completion.json").write_text(
        json.dumps(
            {
                "status": "TRAIN_ONLY_FACTOR_PREDICTIONS_COMPLETE",
                "seed": seed,
                "sample_count": 72,
                "arm_count": 5,
                "test_forwards": 0,
                "parameter_updates": 0,
                "predictions_sha256": sha256_file(path),
            }
        )
    )
    assert len(verify_raw(tmp_path, seed, sample_rows)) == 360
    rows[0]["reference"] = "green"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="not complete"):
        verify_raw(tmp_path, seed, sample_rows)
    completion = json.loads((d / "completion.json").read_text())
    completion["predictions_sha256"] = sha256_file(path)
    (d / "completion.json").write_text(json.dumps(completion))
    with pytest.raises(ValueError, match="label isolation"):
        verify_raw(tmp_path, seed, sample_rows)
