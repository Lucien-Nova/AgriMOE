from __future__ import annotations

import pytest

from scripts.materialize_w35_answer_mode_residual_selector_v1 import (
    route_source,
    select_rows,
)


def _row(sample_id: str, mode: str, prediction: str, *, scored: bool) -> dict:
    row = {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "task_id": 1,
        "answer_mode": mode,
        "options": [],
        "valid_letters": [],
        "max_new_tokens": 8,
        "prediction": prediction,
        "candidates": [],
        "candidate_scores": None,
        "decoder_variant": "aligned_native",
    }
    if scored:
        row["reference"] = "gold"
    return row


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("generation", "parent"),
        ("short", "residual"),
        ("choice", "residual"),
        ("numeric", "residual"),
        ("numeric_range", "residual"),
    ],
)
def test_route_uses_only_answer_mode(mode: str, expected: str) -> None:
    assert route_source(mode) == expected


def test_select_rows_keeps_parent_generation_and_residual_structured() -> None:
    parent = [
        _row("generation", "generation", "parent generation", scored=False),
        _row("short", "short", "parent short", scored=False),
    ]
    residual = [
        _row("generation", "generation", "residual generation", scored=False),
        _row("short", "short", "residual short", scored=False),
    ]

    selected, counts = select_rows(parent, residual, scored=False, expected_count=2)

    assert [row["prediction"] for row in selected] == [
        "parent generation",
        "residual short",
    ]
    assert counts == {"parent": 1, "residual": 1}


def test_select_rows_accepts_scored_pair() -> None:
    parent = [
        _row("generation", "generation", "parent", scored=True),
        _row("choice", "choice", "A", scored=True),
    ]
    residual = [
        _row("generation", "generation", "residual", scored=True),
        _row("choice", "choice", "B", scored=True),
    ]

    selected, _ = select_rows(parent, residual, scored=True, expected_count=2)

    assert selected[0]["prediction"] == "parent"
    assert selected[1]["prediction"] == "B"
    assert all(row["reference"] == "gold" for row in selected)


def test_select_rows_rejects_reference_in_public_inputs() -> None:
    parent = [
        _row("generation", "generation", "parent", scored=True),
        _row("short", "short", "parent", scored=True),
    ]
    residual = [dict(row) for row in parent]

    with pytest.raises(ValueError, match="Reference leaked"):
        select_rows(parent, residual, scored=False, expected_count=2)


def test_select_rows_rejects_identity_or_order_drift() -> None:
    parent = [
        _row("generation", "generation", "parent", scored=False),
        _row("short", "short", "parent", scored=False),
    ]
    residual = [
        _row("short", "short", "residual", scored=False),
        _row("generation", "generation", "residual", scored=False),
    ]

    with pytest.raises(ValueError, match="identity/order drift"):
        select_rows(parent, residual, scored=False, expected_count=2)


def test_route_rejects_unknown_answer_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported answer mode"):
        route_source("unknown")
