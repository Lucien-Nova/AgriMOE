from __future__ import annotations

import pytest

from scripts.evaluate_uft_r2s_w36_w35_loss_selector_development import select_rows


def _row(sample_id: str, mode: str, prediction: str, loss: float) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "answer_mode": mode,
        "reference": "gold",
        "prompt_sha256": f"prompt-{sample_id}",
        "prediction": prediction,
        "matched_language_loss": loss,
    }


def test_selector_keeps_w35_generation_and_uses_w28_on_tie() -> None:
    w35 = [
        _row("generation", "generation", "w35-generation", 9.0),
        _row("short", "short", "w35-short", 1.0),
    ]
    w28 = [
        _row("generation", "generation", "w28-generation", 0.1),
        _row("short", "short", "w28-short", 1.0),
    ]

    selected, counts = select_rows(w35, w28)

    assert [row["prediction"] for row in selected] == [
        "w35-generation",
        "w28-short",
    ]
    assert [row["selector_source"] for row in selected] == ["w35", "w28"]
    assert counts == {"w28": 1, "w35": 1}


def test_selector_uses_w35_when_non_generation_loss_is_lower() -> None:
    w35 = [_row("short", "short", "w35", 0.5)]
    w28 = [_row("short", "short", "w28", 0.6)]

    selected, counts = select_rows(w35, w28)

    assert selected[0]["prediction"] == "w35"
    assert selected[0]["selector_source"] == "w35"
    assert counts == {"w28": 0, "w35": 1}


def test_selector_rejects_mismatched_frozen_row_identity() -> None:
    w35 = [_row("one", "short", "w35", 0.5)]
    w28 = [_row("two", "short", "w28", 0.5)]

    with pytest.raises(ValueError, match="identity differs"):
        select_rows(w35, w28)
