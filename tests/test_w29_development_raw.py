from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w29_development_raw as raw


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


def primary_metrics(value: float = 0.45) -> dict[str, object]:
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


def test_boundary_rejects_any_formal_forward() -> None:
    protocol = {"data_boundary": boundary()}
    raw.validate_boundary(protocol)
    protocol["data_boundary"]["formal_test_forwards"] = 1
    with pytest.raises(PermissionError, match="Development-only"):
        raw.validate_boundary(protocol)


def test_primary_result_requires_passing_checkpoint_identity() -> None:
    checkpoint = {"path": "/tmp/checkpoint.pt", "sha256": "checkpoint"}
    result = {
        "format_version": 1,
        "status": raw.EXPECTED_TRAINING_RESULT_STATUS,
        "mode": "primary",
        "checks": {"all": True},
        "training": {"optimizer_steps": 5250},
        "policy_audit": {
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
        },
        "checkpoint": checkpoint,
        "artifact_audit": {"protocol": {"sha256": "protocol"}},
    }
    raw.validate_primary_result(result, checkpoint, "protocol", 5250)
    failed = deepcopy(result)
    failed["checks"]["all"] = False
    with pytest.raises(ValueError, match="frozen passing"):
        raw.validate_primary_result(failed, checkpoint, "protocol", 5250)


def test_raw_gates_cover_floors_and_regression_limits() -> None:
    metrics = {
        raw.RAW_LABEL: primary_metrics(),
        raw.W28_LABEL: primary_metrics(0.393),
    }
    candidate_rows = [{"prediction": "yes", "train_candidates": ["yes", "no"]}]
    checks = raw.raw_gate_checks(
        gate_protocol(), metrics, candidate_rows, parameters_unchanged=True
    )
    assert all(checks.values())

    metrics[raw.RAW_LABEL]["primary"]["dataset"]["B"] = 0.40
    checks = raw.raw_gate_checks(
        gate_protocol(), metrics, candidate_rows, parameters_unchanged=True
    )
    assert checks["maximum_any_dataset_drop_vs_w28"] is False


def test_w28_control_requires_complete_aligned_composite_rows() -> None:
    result = {
        "status": "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED",
        "paper_gate_passed": True,
        "decision_checks": {"all": True},
        "cross_fitted_composite_predictions": [{"sample_id": "a"}],
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    raw.validate_w28_result(result, 1)
    with pytest.raises(ValueError, match="frozen W28"):
        raw.validate_w28_result(result, 2)
