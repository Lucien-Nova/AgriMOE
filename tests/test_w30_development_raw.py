from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w30_development_raw as raw


def boundary() -> dict[str, object]:
    return {
        "allowed_partitions": ["development"],
        "parameter_updates": 0,
        "retained_or_test_forwards": 0,
        "formal_test_forwards": 0,
        "formal_consumption_markers": 0,
        "candidate_manifest_source": "train_only_frozen_audit",
        "formal_evaluation_authorized": False,
    }


def metrics(value: float = 0.46) -> dict[str, object]:
    return {
        "overall": {"per_sample": [{}] * 4867},
        "primary": {
            "macro_dataset_task": value,
            "answer_mode": {
                "choice": 0.50,
                "generation": 0.43,
                "numeric": 0.36,
                "numeric_range": 0.68,
                "short": 0.40,
            },
            "dataset": {"A": 0.45, "B": 0.44},
        },
    }


def gate_protocol() -> dict[str, object]:
    return {
        "evaluation": {"sample_count": 4867},
        "gates": {
            "minimum_macro_dataset_task": 0.42,
            "minimum_generation_token_f1": 0.4174573135829538,
            "minimum_short_task_correct": 0.3894736842105263,
            "maximum_any_answer_mode_drop_vs_w28": 0.02,
            "maximum_any_dataset_drop_vs_w28": 0.03,
        },
    }


def test_boundary_rejects_formal_forward() -> None:
    protocol = {"data_boundary": boundary()}
    raw.validate_boundary(protocol)
    protocol["data_boundary"]["formal_test_forwards"] = 1
    with pytest.raises(PermissionError, match="Development-only"):
        raw.validate_boundary(protocol)


def test_raw_gates_cover_floors_and_regression_limits() -> None:
    values = {raw.RAW_LABEL: metrics(), raw.W28_LABEL: metrics(0.40)}
    rows = [{"prediction": "yes", "train_candidates": ["yes", "no"]}]
    checks = raw.raw_gate_checks(gate_protocol(), values, rows, parameters_unchanged=True)
    assert all(checks.values())
    values[raw.RAW_LABEL]["primary"]["dataset"]["B"] = 0.40
    checks = raw.raw_gate_checks(gate_protocol(), values, rows, parameters_unchanged=True)
    assert checks["maximum_any_dataset_drop_vs_w28"] is False


def test_primary_result_requires_all_train_only_checks() -> None:
    checkpoint = {"path": "/tmp/checkpoint.pt", "sha256": "checkpoint"}
    result = {
        "format_version": 1,
        "status": raw.EXPECTED_TRAINING_RESULT_STATUS,
        "mode": "primary",
        "checks": {"all": True},
        "training": {"optimizer_steps": 1500},
        "policy_audit": {
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
        },
        "checkpoint": checkpoint,
        "artifact_audit": {"protocol": {"sha256": "protocol"}},
    }
    raw.validate_primary_result(result, checkpoint, "protocol", 1500)
    failed = deepcopy(result)
    failed["checks"]["all"] = False
    with pytest.raises(ValueError, match="frozen passing"):
        raw.validate_primary_result(failed, checkpoint, "protocol", 1500)
