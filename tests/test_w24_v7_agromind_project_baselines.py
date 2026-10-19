from __future__ import annotations

import pytest

from scripts import compare_uft_r2s_w24_v7_agromind_project_baselines as comparison


def test_merge_on_current_preserves_current_contract_and_order() -> None:
    current = [
        {"sample_id": "b", "prediction": "new", "reference": "B"},
        {"sample_id": "a", "prediction": "new", "reference": "A"},
    ]
    baseline = [
        {"sample_id": "a", "prediction": "old-a"},
        {"sample_id": "b", "prediction": "old-b"},
        {"sample_id": "extra", "prediction": "unused"},
    ]
    merged = comparison.merge_on_current(current, baseline)
    assert [row["sample_id"] for row in merged] == ["b", "a"]
    assert [row["prediction"] for row in merged] == ["old-b", "old-a"]
    assert [row["reference"] for row in merged] == ["B", "A"]


def test_merge_requires_complete_retained_coverage() -> None:
    with pytest.raises(ValueError, match="misses current retained sample"):
        comparison.merge_on_current(
            [{"sample_id": "a"}, {"sample_id": "b"}],
            [{"sample_id": "a", "prediction": "A"}],
        )


def test_paired_bootstrap_is_deterministic_and_uses_exact_pairs() -> None:
    current = {
        "per_sample": [
            {"sample_id": "a", "task_correct": 1.0},
            {"sample_id": "b", "task_correct": 1.0},
            {"sample_id": "c", "task_correct": 0.0},
        ]
    }
    baseline = {
        "per_sample": [
            {"sample_id": "a", "task_correct": 0.0},
            {"sample_id": "b", "task_correct": 1.0},
            {"sample_id": "c", "task_correct": 0.0},
        ]
    }
    first = comparison.paired_task_correctness(
        current, baseline, seed=7, repeats=200
    )
    second = comparison.paired_task_correctness(
        current, baseline, seed=7, repeats=200
    )
    assert first == second
    assert first["difference"] == pytest.approx(1 / 3)
    assert first["current_win_rate"] == pytest.approx(1 / 3)
    assert first["current_loss_rate"] == 0.0


def test_compact_metrics_drops_per_sample_rows() -> None:
    result = comparison.compact_metrics(
        {
            "sample_count": 1,
            "micro": {"task_correct": 1.0},
            "per_sample": [{"sample_id": "a"}],
        }
    )
    assert result == {"sample_count": 1, "micro": {"task_correct": 1.0}}
