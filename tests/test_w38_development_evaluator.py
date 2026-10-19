from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from scripts.audit_uft_r2s_w38_checkpoint_lineage import tensor_contract
from scripts.evaluate_uft_r2s_w38_structured_rescue_development import (
    W38_PROTOCOL_STATUS,
    W38_TRAINING_STATUS,
    validate_w35_parent_lineage,
    validate_w38_checkpoint_metadata,
    validate_w38_lineage_manifest,
    validate_w38_training_protocol,
    validate_w38_training_result,
)


def _training_protocol() -> dict[str, object]:
    return {
        "scope": "w38 authorized primary",
        "status": W38_PROTOCOL_STATUS,
        "authorization": {
            "primary_training": True,
            "development_evaluation": False,
            "formal_evaluation": False,
        },
        "parents": {
            "w24_checkpoint": {"sha256": "w24"},
            "w25_checkpoint": {"sha256": "w25"},
            "w35_checkpoint": {"sha256": "w35"},
        },
        "data_boundary": {
            "allowed_source_partitions": ["train"],
            "parameter_updates_from": ["train_fit"],
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
            "existing_consumed_formal_manifests_may_be_reused": False,
        },
        "sampling": {
            "answer_mode_weights": {
                "choice": 0.05,
                "generation": 0.30,
                "numeric": 0.15,
                "numeric_range": 0.25,
                "short": 0.25,
            }
        },
        "training": {
            "total_sample_exposures": 4800,
            "total_optimizer_steps": 300,
            "phases": [
                {"sample_exposures": 1600, "optimizer_steps": 100},
                {"sample_exposures": 3200, "optimizer_steps": 200},
            ],
        },
        "execution": {"modes": {"primary": {"seed": 20260871}}},
        "replication_contract": {
            "development_observed_before_registration": False,
            "formal_or_retained_observed_or_reused": False,
        },
    }


def _training_result() -> dict[str, object]:
    return {
        "format_version": 1,
        "scope": "w38 authorized primary",
        "status": W38_TRAINING_STATUS,
        "mode": "primary",
        "checks": {"train_only": True},
        "training": {
            "sample_exposures": 4800,
            "optimizer_steps": 300,
            "mean_losses": {
                "answer_mode_weight": 1.25,
                "candidate_ranking_disabled_for_structured": 0.65,
                "used_candidate_ranking": 0.05,
            },
        },
        "checkpoint": {"path": "/tmp/w38.pt", "sha256": "checkpoint"},
        "artifact_audit": {
            "protocol": {"sha256": "protocol"},
            "parents": {"w35_checkpoint": {"sha256": "w35"}},
        },
        "model_audit": {"w35_parent_checkpoint_sha256": "w35"},
        "policy_audit": {
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
        },
    }


def test_training_protocol_requires_explicit_primary_authorization() -> None:
    protocol = _training_protocol()
    validate_w38_training_protocol(protocol)

    unauthorized = deepcopy(protocol)
    unauthorized["authorization"]["primary_training"] = False
    with pytest.raises(ValueError, match="authorized frozen primary"):
        validate_w38_training_protocol(unauthorized)


def test_training_protocol_rejects_pre_registration_development_observation() -> None:
    protocol = _training_protocol()
    protocol["replication_contract"]["development_observed_before_registration"] = True

    with pytest.raises(ValueError, match="authorized frozen primary"):
        validate_w38_training_protocol(protocol)


def test_training_result_accepts_exact_train_only_contract() -> None:
    validate_w38_training_result(
        _training_result(),
        {"path": "/tmp/w38.pt", "sha256": "checkpoint"},
        "protocol",
        _training_protocol(),
    )


def test_training_result_rejects_any_development_forward() -> None:
    result = _training_result()
    result["policy_audit"]["development_forwards"] = 1

    with pytest.raises(ValueError, match="complete authorized Train-only"):
        validate_w38_training_result(
            result,
            {"path": "/tmp/w38.pt", "sha256": "checkpoint"},
            "protocol",
            _training_protocol(),
        )


def test_checkpoint_metadata_binds_protocol_parent_budget_and_seed() -> None:
    checkpoint = {
        "format_version": 1,
        "scope": "w38 authorized primary",
        "protocol_sha256": "protocol",
        "parent_checkpoint_sha256": {"w24": "w24", "w25": "w25"},
        "model_state": {"weight": torch.ones(1)},
        "optimizer_steps": 300,
        "seed": 20260871,
    }

    state = validate_w38_checkpoint_metadata(
        checkpoint, _training_protocol(), "protocol"
    )
    assert set(state) == {"weight"}

    checkpoint["protocol_sha256"] = "different"
    with pytest.raises(ValueError, match="tensor contract or lineage"):
        validate_w38_checkpoint_metadata(
            checkpoint, _training_protocol(), "protocol"
        )


def test_lineage_manifest_binds_frozen_training_artifacts() -> None:
    artifacts = {
        "w38_training_protocol": {"sha256": "protocol"},
        "w38_training_result": {"sha256": "result"},
        "w38_checkpoint": {"sha256": "checkpoint"},
    }
    manifest = {
        "format_version": 1,
        "status": "W38_CHECKPOINT_LINEAGE_AUDIT_COMPLETED",
        "development_forwards_before_audit": 0,
        "artifacts": {
            "training_protocol": {"sha256": "protocol"},
            "training_result": {"sha256": "result"},
            "checkpoint": {"sha256": "checkpoint"},
            "w35_checkpoint": {"sha256": "w35"},
            "w29_checkpoint": {"sha256": "w29"},
        },
        "direct_parent": {"w35_checkpoint_sha256": "w35"},
        "indirect_parent": {"w29_checkpoint_sha256": "w29"},
        "checkpoint_contract": {"all_tensors_finite": True},
        "checks": {"lineage": True},
    }

    validate_w38_lineage_manifest(manifest, artifacts)
    manifest["artifacts"]["checkpoint"]["sha256"] = "different"
    with pytest.raises(ValueError, match="lineage manifest"):
        validate_w38_lineage_manifest(manifest, artifacts)


def test_w35_parent_lineage_rejects_wrong_protocol_hash() -> None:
    with pytest.raises(ValueError, match="W35 parent protocol SHA-256"):
        validate_w35_parent_lineage(
            _training_protocol(),
            {
                "parents": {
                    "w35_training_protocol": {
                        "path": "/missing",
                        "sha256": "wrong",
                    }
                }
            },
        )


def test_tensor_contract_records_dtype_shape_and_finite_state() -> None:
    contract = tensor_contract(
        {"finite": torch.ones(2, dtype=torch.float32), "bad": torch.tensor([float("nan")])}
    )

    assert contract["tensor_count"] == 2
    assert contract["parameter_count"] == 3
    assert contract["all_tensors_finite"] is False
    assert {row["name"] for row in contract["tensors"]} == {"bad", "finite"}
