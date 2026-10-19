"""CPU-only contract tests for selective expert Development evaluation."""
from __future__ import annotations

import copy

import pytest

from scripts import evaluate_agrimoe_selective_expert_bypass_dev as selective


def _report() -> dict:
    deltas = {
        "cddm::task_3": {
            "zero_expert_0": 0.06,
            "zero_expert_1": 0.06,
            "zero_expert_2": -0.01,
            "zero_expert_3": 0.0,
        }
    }
    return {
        "status": "TRAIN_EXPERT_LEAVE_ONE_OUT_COMPLETE",
        "single_expert_zero_minus_full_task_f1": deltas,
        "selection_rule": {
            "metric": "single_expert_zero_minus_full_task_f1",
            "operator": ">=",
            "threshold": 0.05,
            "maximum_selected_experts_per_task": 1,
            "tie_break": "lowest_expert_index",
        },
        "selected_expert_bypasses": {"cddm::task_3": 0},
        "optimizer_updates": 0,
        "calibration_forwards": 0,
        "test_forwards": 0,
        "formal_test_used": False,
        "plantdoc400_references_read": False,
        "promote": False,
    }


def test_recomputes_frozen_train_selection():
    assert selective.selected_experts_from_report(_report()) == {"cddm::task_3": 0}


def test_rejects_selection_or_scope_drift():
    report = _report()
    report["selected_expert_bypasses"] = {"cddm::task_3": 1}
    with pytest.raises(ValueError, match="selection differs"):
        selective.selected_experts_from_report(report)
    report = copy.deepcopy(_report())
    report["test_forwards"] = 1
    with pytest.raises(ValueError, match="frozen diagnostic"):
        selective.selected_experts_from_report(report)
