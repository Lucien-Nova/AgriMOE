from __future__ import annotations

import pytest

from scripts.finalize_qwen25_vl7b_plantexpert80k_development import select_candidate
from scripts.prepare_qwen25_vl7b_plantexpert80k_development_protocol import (
    TRAIN_RESULT_STATUS,
    validate_training_result,
)


def training_result() -> dict:
    return {
        "status": TRAIN_RESULT_STATUS,
        "protocol_sha256": "protocol",
        "arm": "b1_warm_moe",
        "training": {"train_exposures": 80_000, "optimizer_updates": 10_000},
        "invariants": {
            "dense_parent_loaded": True,
            "expert_clones_exact_at_initialization": True,
            "frozen_parameters_unchanged": True,
            "required_gradients_present": True,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
        "checkpoint": {"sha256": "checkpoint"},
    }


def test_development_requires_complete_train_only_candidate() -> None:
    value = training_result()
    validate_training_result(
        value,
        arm="b1_warm_moe",
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
    )
    value["invariants"]["test_forwards"] = 1
    with pytest.raises(ValueError, match="complete passing Train-only"):
        validate_training_result(
            value,
            arm="b1_warm_moe",
            protocol_sha256="protocol",
            checkpoint_sha256="checkpoint",
        )


def test_candidate_freezes_only_when_every_gate_passes() -> None:
    assert select_candidate("b1_warm_moe", {"a": True, "b": True}) == "b1_warm_moe"
    assert select_candidate("b1_warm_moe", {"a": True, "b": False}) is None
