"""CPU-only tests for Train-selected selective residual bypass."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evaluate_agrimoe_selective_residual_bypass_dev",
    ROOT / "scripts/evaluate_agrimoe_selective_residual_bypass_dev.py",
)
assert SPEC and SPEC.loader
selective = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selective)


def _report(deltas: dict[str, float]) -> dict[str, object]:
    return {
        "status": "TRAIN_RESIDUAL_CAUSAL_PROBE_COMPLETE",
        "zero_minus_full_task_f1": deltas,
        "optimizer_updates": 0,
        "calibration_forwards": 0,
        "test_forwards": 0,
        "promote": False,
    }


def test_selection_threshold_is_inclusive_and_below_threshold_is_rejected():
    report = _report(
        {
            "cddm::task_0": 0.049999999,
            "cddm::task_1": 0.05,
            "cddm::task_2": 0.050000001,
        }
    )
    assert selective.select_task_bypasses(report) == ["cddm::task_1", "cddm::task_2"]


def test_frozen_train96_rule_selects_only_cddm_task_3():
    report = _report(
        {
            "cddm::task_0": -0.10,
            "cddm::task_1": 0.01,
            "cddm::task_2": 0.049,
            "cddm::task_3": 0.081,
            "cddm::task_4": -0.02,
            "cddm::task_5": 0.0,
            "plantexpertvqa::task_0": 0.03,
            "plantexpertvqa::task_1": -0.04,
            "plantexpertvqa::task_2": 0.02,
            "plantexpertvqa::task_3": 0.0499,
            "plantexpertvqa::task_4": -0.01,
            "plantexpertvqa::task_5": 0.04,
        }
    )
    assert selective.select_task_bypasses(report) == ["cddm::task_3"]
    assert selective.EXPECTED_SELECTED_TASKS == ["cddm::task_3"]


def test_selection_rejects_non_frozen_or_threshold_drift():
    report = _report({"cddm::task_3": 0.08})
    report["test_forwards"] = 1
    with pytest.raises(ValueError, match="frozen non-promoting"):
        selective.select_task_bypasses(report)
    with pytest.raises(ValueError, match="threshold drift"):
        selective.select_task_bypasses(_report({"cddm::task_3": 0.08}), 0.049)
