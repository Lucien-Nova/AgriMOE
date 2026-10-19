from __future__ import annotations

import pytest

from scripts import compare_uft_r2s_w24_v7_pdd_project_baselines as comparison


def test_index_unique_rejects_duplicate_sample_ids() -> None:
    with pytest.raises(ValueError, match="duplicate sample_id"):
        comparison.index_unique(
            [{"sample_id": "one"}, {"sample_id": "one"}], "rows"
        )


def test_merge_on_current_preserves_current_contract_and_uses_old_prediction() -> None:
    current = [
        {
            "sample_id": "two",
            "prediction": "new-b",
            "reference": "B",
            "answer_mode": "choice",
            "valid_letters": ["A", "B"],
        },
        {
            "sample_id": "one",
            "prediction": "new-a",
            "reference": "A",
            "answer_mode": "choice",
            "valid_letters": ["A", "B"],
        },
    ]
    baseline = [
        {"sample_id": "one", "prediction": "old-a"},
        {"sample_id": "two", "prediction": "old-b"},
        {"sample_id": "extra", "prediction": "unused"},
    ]
    merged = comparison.merge_on_current(current, baseline)
    assert [row["sample_id"] for row in merged] == ["two", "one"]
    assert [row["prediction"] for row in merged] == ["old-b", "old-a"]
    assert [row["reference"] for row in merged] == ["B", "A"]


def test_merge_on_current_requires_full_retained_coverage() -> None:
    with pytest.raises(ValueError, match="misses current retained sample"):
        comparison.merge_on_current(
            [{"sample_id": "one"}, {"sample_id": "two"}],
            [{"sample_id": "one", "prediction": "A"}],
        )
