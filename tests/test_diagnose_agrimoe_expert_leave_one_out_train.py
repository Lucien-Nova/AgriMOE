"""CPU-only selection tests for the Train96 expert leave-one-out diagnostic."""
from __future__ import annotations

import pytest

from scripts import diagnose_agrimoe_expert_leave_one_out_train as leave_one_out


def _values(*values: float) -> dict[str, float]:
    return {f"zero_expert_{index}": value for index, value in enumerate(values)}


def test_selects_largest_delta_at_inclusive_threshold():
    selected = leave_one_out.select_expert_bypasses(
        {
            "cddm::task_0": _values(0.049, 0.05, 0.04, -0.1),
            "cddm::task_1": _values(0.01, 0.06, 0.08, 0.07),
            "cddm::task_2": _values(-0.1, 0.0, 0.049, 0.02),
        }
    )
    assert selected == {"cddm::task_0": 1, "cddm::task_1": 2}


def test_tie_breaks_to_lowest_expert_index():
    assert leave_one_out.select_expert_bypasses(
        {"plantexpertvqa::task_3": _values(0.1, 0.1, 0.08, 0.1)}
    ) == {"plantexpertvqa::task_3": 0}


def test_rejects_threshold_or_condition_drift():
    with pytest.raises(ValueError, match="threshold drift"):
        leave_one_out.select_expert_bypasses({"cddm::task_0": _values(0.1, 0.0, 0.0, 0.0)}, 0.1)
    with pytest.raises(ValueError, match="expert conditions differ"):
        leave_one_out.select_expert_bypasses(
            {"cddm::task_0": {"zero_expert_0": 0.1}}
        )
