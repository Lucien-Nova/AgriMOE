from __future__ import annotations

import pytest

from scripts.evaluate_qwen25_vl7b_scale3072_development import (
    SCALE_ARM_TO_TRAINING_ARM,
)
from scripts.finalize_qwen25_vl7b_scale3072_development import (
    select_delivery_candidate,
)
from scripts.prepare_qwen25_vl7b_scale3072_development_protocol import (
    validate_scale_training_result,
)


def training_result(arm: str) -> dict:
    return {
        "status": "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED",
        "protocol_sha256": "protocol-sha",
        "arm": arm,
        "training": {"train_exposures": 3_072, "optimizer_updates": 384},
        "invariants": {
            "dense_parent_loaded": True,
            "expert_clones_exact_at_initialization": True,
            "frozen_parameters_unchanged": True,
            "required_gradients_present": True,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "checkpoint": {"sha256": "checkpoint-sha"},
    }


def test_scale_development_runner_exposes_equal_exposure_arms() -> None:
    assert SCALE_ARM_TO_TRAINING_ARM == {
        "b1_warm_moe": "b1_warm_moe",
        "b2_warm_moe_gate": "b2_warm_moe_gate",
    }


@pytest.mark.parametrize("arm", ["b1_warm_moe", "b2_warm_moe_gate"])
def test_scale_training_validator_accepts_complete_train_only_result(arm: str) -> None:
    validate_scale_training_result(
        training_result(arm),
        arm=arm,
        protocol_sha256="protocol-sha",
        checkpoint_sha256="checkpoint-sha",
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("development_forwards", 1),
        ("test_forwards", 1),
        ("native_dense_ffn_replacements", 1),
        ("required_gradients_present", False),
    ],
)
def test_scale_training_validator_rejects_scope_or_invariant_failure(
    key: str, value: object
) -> None:
    result = training_result("b1_warm_moe")
    result["invariants"][key] = value
    with pytest.raises(ValueError, match="Train-only"):
        validate_scale_training_result(
            result,
            arm="b1_warm_moe",
            protocol_sha256="protocol-sha",
            checkpoint_sha256="checkpoint-sha",
        )


def test_candidate_selection_prefers_best_eligible_arm_and_b1_on_tie() -> None:
    passing = {
        "b1_warm_moe": {"all": True},
        "b2_warm_moe_gate": {"all": True},
    }
    assert (
        select_delivery_candidate(
            passing, {"b1_warm_moe": 0.50, "b2_warm_moe_gate": 0.51}
        )
        == "b2_warm_moe_gate"
    )
    assert (
        select_delivery_candidate(
            passing, {"b1_warm_moe": 0.51, "b2_warm_moe_gate": 0.51}
        )
        == "b1_warm_moe"
    )


def test_candidate_selection_rejects_failed_delivery_arms() -> None:
    failing = {
        "b1_warm_moe": {"delivery": False},
        "b2_warm_moe_gate": {"delivery": False},
    }
    assert (
        select_delivery_candidate(
            failing, {"b1_warm_moe": 0.60, "b2_warm_moe_gate": 0.61}
        )
        is None
    )
