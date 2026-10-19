from __future__ import annotations

import copy

import pytest

from scripts.prepare_qwen25_vl7b_rgb_plantexpert80k_protocol import (
    EXPECTED_SCALE_STATUS,
    REQUIRED_B2_CHECKS,
    fallback_arm,
    validate_scale_report,
)


def report() -> dict:
    return {
        "status": EXPECTED_SCALE_STATUS,
        "selected_candidate": None,
        "sample_count": 4_867,
        "protocol": {
            "sha256": "f5a9a6ef3a415fc09059faf0a5affd0f9663de9973b5b0e6b7ec9087a467ddee"
        },
        "arms": {
            arm: {"metrics": {"sample_count": 4_867}}
            for arm in ("b1_warm_moe", "b2_warm_moe_gate")
        },
        "gate_comparison_b2_minus_b1": {
            "macro_dataset_task_difference": 0.01,
            "minimum_dataset_task_difference": -0.01,
            "paired_bootstrap": {"ci95_lower": 0.001},
        },
        "decision_checks": {
            "b2_warm_moe_gate": {name: True for name in REQUIRED_B2_CHECKS}
        },
        "policy_audit": {
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }


def test_terminal_scale_failure_is_required() -> None:
    value = report()
    validate_scale_report(value)
    value["selected_candidate"] = "b1_warm_moe"
    with pytest.raises(ValueError, match="terminal Development-only failure"):
        validate_scale_report(value)


def test_answer_gate_is_retained_only_after_all_relative_checks() -> None:
    value = report()
    assert fallback_arm(value) == "b2_warm_moe_gate"
    unsafe = copy.deepcopy(value)
    unsafe["decision_checks"]["b2_warm_moe_gate"]["visual_dependence_positive"] = False
    assert fallback_arm(unsafe) == "b1_warm_moe"
    regressed = copy.deepcopy(value)
    regressed["gate_comparison_b2_minus_b1"]["macro_dataset_task_difference"] = -0.001
    assert fallback_arm(regressed) == "b1_warm_moe"
