from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/aggregate_stage1_track_v_sealed.py"
SPEC = importlib.util.spec_from_file_location("aggregate_track_v_sealed", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_three_seed_summary_preserves_fully_undefined_metric() -> None:
    summary = MODULE.summarize_three_seed([None, None, None])

    assert summary["defined"] is False


def test_three_seed_summary_rejects_partial_undefined_metric() -> None:
    with pytest.raises(ValueError, match="all three seeds or none"):
        MODULE.summarize_three_seed([1.0, None, 2.0])


def test_find_probe_requires_exact_identity() -> None:
    groups = [
        {"dataset": "bigearthnet", "modality": "rgb", "model_code": "V7"},
    ]

    assert MODULE.find_probe(groups, "bigearthnet", "rgb", "V7") is groups[0]
