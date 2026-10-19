from __future__ import annotations

import pytest

from scripts.evaluate_uft_r2s_w38_w28_loss_selector_development import select_rows


def _row(sample_id: str, mode: str, loss: float, prediction: str) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "task_id": 1,
        "answer_mode": mode,
        "reference": "gold",
        "options": [],
        "valid_letters": [],
        "prompt_sha256": "prompt",
        "matched_language_loss": loss,
        "prediction": prediction,
    }


def test_selector_uses_lower_loss_for_every_answer_mode_and_ties_to_w28() -> None:
    w38 = [
        _row("one", "generation", 0.7, "w38-generation"),
        _row("two", "short", 0.4, "w38-short"),
        _row("three", "numeric", 0.5, "w38-numeric"),
    ]
    w28 = [
        _row("one", "generation", 0.8, "w28-generation"),
        _row("two", "short", 0.6, "w28-short"),
        _row("three", "numeric", 0.5, "w28-numeric"),
    ]

    selected, sources, modes = select_rows(w38, w28)

    assert [row["prediction"] for row in selected] == [
        "w38-generation",
        "w38-short",
        "w28-numeric",
    ]
    assert sources == {"w28": 1, "w38": 2}
    assert modes == {
        "generation::w38": 1,
        "numeric::w28": 1,
        "short::w38": 1,
    }


def test_selector_rejects_identity_mismatch_even_when_sample_id_matches() -> None:
    w38 = [_row("one", "short", 0.5, "w38")]
    w28 = [_row("one", "numeric", 0.5, "w28")]

    with pytest.raises(ValueError, match="identity differs"):
        select_rows(w38, w28)


def test_selector_rejects_non_finite_loss() -> None:
    w38 = [_row("one", "short", float("nan"), "w38")]
    w28 = [_row("one", "short", 0.5, "w28")]

    with pytest.raises(ValueError, match="non-finite"):
        select_rows(w38, w28)
