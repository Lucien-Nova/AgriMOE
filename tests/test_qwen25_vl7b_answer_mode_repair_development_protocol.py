from __future__ import annotations

import pytest

from scripts.prepare_qwen25_vl7b_answer_mode_repair_development_protocol import (
    validate_c1_training_result,
    validate_reusable_baseline,
)


def reusable_result() -> dict:
    return {
        "status": "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED",
        "arm": "b0_dense_continue",
        "sample_count": 4_867,
        "checks": {"complete": True, "stable": True},
        "policy_audit": {"parameter_updates": 0, "test_forwards": 0},
    }


def test_reusable_baseline_requires_complete_development_only_result() -> None:
    validate_reusable_baseline(reusable_result())


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("root", "sample_count", 4_866),
        ("policy_audit", "parameter_updates", 1),
        ("policy_audit", "test_forwards", 1),
        ("checks", "stable", False),
    ],
)
def test_reusable_baseline_rejects_incomplete_or_test_touched_result(
    section: str, key: str, value: object
) -> None:
    result = reusable_result()
    if section == "root":
        result[key] = value
    else:
        result[section][key] = value
    with pytest.raises(ValueError, match="reusable"):
        validate_reusable_baseline(result)


def valid_c1_result() -> dict:
    return {
        "status": "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED",
        "protocol_sha256": "protocol-sha",
        "arm": "b1_warm_moe",
        "invariants": {
            "dense_parent_loaded": True,
            "expert_clones_exact_at_initialization": True,
            "frozen_parameters_unchanged": True,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
            "required_gradients_present": True,
        },
        "checkpoint": {"sha256": "checkpoint-sha"},
    }


def test_c1_validator_accepts_expected_zero_count_invariants() -> None:
    validate_c1_training_result(
        valid_c1_result(),
        protocol_sha256="protocol-sha",
        checkpoint_sha256="checkpoint-sha",
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("required_gradients_present", False),
        ("native_dense_ffn_replacements", 1),
        ("development_forwards", 1),
        ("test_forwards", 1),
    ],
)
def test_c1_validator_rejects_failed_or_nonzero_invariants(
    key: str, value: object
) -> None:
    result = valid_c1_result()
    result["invariants"][key] = value
    with pytest.raises(ValueError, match="C1 Train-only"):
        validate_c1_training_result(
            result,
            protocol_sha256="protocol-sha",
            checkpoint_sha256="checkpoint-sha",
        )
