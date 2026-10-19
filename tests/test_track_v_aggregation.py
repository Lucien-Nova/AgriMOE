from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/aggregate_track_v_linear_probe_development.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_track_v", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_summarize_three_seed_preserves_undefined_metric() -> None:
    summary = MODULE.summarize_three_seed([None, None, None])

    assert summary["defined"] is False
    assert summary["values"] == [None, None, None]


def test_summarize_three_seed_rejects_partial_metric() -> None:
    with pytest.raises(ValueError, match="all three seeds or for none"):
        MODULE.summarize_three_seed([1.0, None, 1.0])


def test_summarize_three_seed_uses_sample_standard_deviation() -> None:
    summary = MODULE.summarize_three_seed([1.0, 2.0, 3.0])

    assert summary["defined"] is True
    assert summary["mean"] == pytest.approx(2.0)
    assert summary["standard_deviation"] == pytest.approx(1.0)
