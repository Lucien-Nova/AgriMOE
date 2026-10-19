from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/aggregate_stage1_common_decoder_sealed.py"
)
SPEC = importlib.util.spec_from_file_location("aggregate_common_sealed", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_paired_improvement_orients_lower_metric_as_positive() -> None:
    candidate = [{"sample_id": ["a", "b"], "mse": [1.0, 2.0]}] * 3
    baseline = [{"sample_id": ["a", "b"], "mse": [2.0, 4.0]}] * 3

    result = MODULE.paired_improvement(
        candidate,
        baseline,
        metric="mse",
        direction="lower",
        seed=7,
    )

    assert result["mean_improvement"] == pytest.approx(1.5)
    assert result["significantly_better"] is True


def test_paired_improvement_rejects_changed_sample_order() -> None:
    candidate = [{"sample_id": ["a", "b"], "mse": [1.0, 2.0]}] * 3
    baseline = [{"sample_id": ["b", "a"], "mse": [2.0, 4.0]}] * 3

    with pytest.raises(RuntimeError, match="sample IDs or order differ"):
        MODULE.paired_improvement(
            candidate,
            baseline,
            metric="mse",
            direction="lower",
            seed=7,
        )
