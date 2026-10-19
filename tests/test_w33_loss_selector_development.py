from __future__ import annotations

from scripts.evaluate_uft_r2s_w33_loss_selector_development import (
    select_rows,
)


def row(sample_id: str, mode: str, loss: float, prediction: str) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "D",
        "task_category": "T",
        "answer_mode": mode,
        "reference": "gold",
        "prompt_sha256": "prompt",
        "matched_language_loss": loss,
        "prediction": prediction,
    }


def test_generation_stays_w29_and_ties_choose_w28() -> None:
    w28 = [row("g", "generation", 1.0, "w28"), row("s", "short", 0.5, "w28")]
    w29 = [row("g", "generation", 0.1, "w29"), row("s", "short", 0.5, "w29")]
    selected, counts = select_rows(w28, w29)
    assert [item["prediction"] for item in selected] == ["w29", "w28"]
    assert counts == {"w28": 1, "w29": 1}
