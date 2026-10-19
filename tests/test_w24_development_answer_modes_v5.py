from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5


def checkpoint_audit() -> dict[str, str]:
    return {"path": "/tmp/v5.pt", "sha256": "v5-sha"}


def training_result() -> dict:
    required = (
        "semantic_progress_active_all_phases",
        "router_phase_task_mi_eligible",
        "router_phase_moe_auxiliary_finite",
        "router_phase_moe_auxiliary_nonzero",
        "router_phase_has_trainable_semantic_parameters",
        "top_decoder_phase_router_frozen",
        "evaluation_full_semantic_progress",
        "development_task_mi_not_below_legacy",
        "source_resolved_answer_modes_sampled",
        "non_router_micro_batch_one",
        "router_micro_batch_multisample",
        "router_sampler_task_mi_capable",
        "formal_test_forwards_still_zero",
    )
    return {
        "format_version": 5,
        "status": answer_v5.EXPECTED_RESULT_STATUS,
        "mode": "development",
        "checks": {name: True for name in required},
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_selection_from_test": False,
        },
        "checkpoint": checkpoint_audit(),
    }


def aligned_row(sample_id: str) -> dict:
    return {
        "sample_id": sample_id,
        "dataset": "CDDM",
        "task_category": "generation",
        "task_id": 0,
        "answer_mode": "generation",
        "reference": "reference",
        "options": [],
        "valid_letters": [],
        "prompt_sha256": "prompt-sha",
        "max_new_tokens": 96,
    }


def test_validate_training_result_requires_structured_gates_and_zero_test() -> None:
    result = training_result()
    answer_v5.validate_training_result(result, checkpoint_audit())

    missing = deepcopy(result)
    missing["checks"]["source_resolved_answer_modes_sampled"] = False
    with pytest.raises(ValueError, match="every frozen Development gate"):
        answer_v5.validate_training_result(missing, checkpoint_audit())

    leaked = deepcopy(result)
    leaked["policy_audit"]["formal_test_forwards"] = 1
    with pytest.raises(ValueError, match="Test boundary"):
        answer_v5.validate_training_result(leaked, checkpoint_audit())


def test_validate_frozen_controls_requires_v4_candidate_alignment() -> None:
    rows = [aligned_row(str(index)) for index in range(4867)]
    result = {
        "format_version": 1,
        "status": answer_v5.EXPECTED_CONTROL_STATUS,
        "answer_mode_gate_passed": True,
        "sample_count": 4867,
        "policy_audit": {
            "formal_test_forwards": 0,
            "retained_or_test_forwards": 0,
            "parameter_updates": 0,
        },
        "predictions": {label: deepcopy(rows) for label in answer_v5.CONTROL_LABELS},
    }
    answer_v5.validate_frozen_controls(result)

    result["predictions"]["full_semantic_v4"][13]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="prompt/scorer contract differs"):
        answer_v5.validate_frozen_controls(result)


def test_decision_checks_require_every_structured_mode_floor() -> None:
    protocol = {
        "decision": {
            "minimum_v5_macro_dataset_task_primary": 0.28,
            "minimum_v5_bootstrap_ci95_lower_vs_v4": 0.0,
            "minimum_choice_primary": 1 / 3,
            "minimum_numeric_primary": 0.3,
            "minimum_numeric_range_primary": 0.38,
            "minimum_short_primary": 0.09,
            "generation_noninferiority_margin": -0.01,
            "routing_gates": {
                "minimum_load": 0.1,
                "maximum_load": 0.6,
                "maximum_load_cv": 0.5,
                "minimum_normalized_entropy": 0.5,
                "minimum_task_expert_mutual_information": 0.001,
            },
        }
    }
    candidate = {
        "primary": {
            "macro_dataset_task": 0.3,
            "answer_mode": {
                "choice": 0.5,
                "generation": 0.4,
                "numeric": 0.4,
                "numeric_range": 0.5,
                "short": 0.1,
            },
        }
    }
    metrics = {
        answer_v5.CANDIDATE_LABEL: candidate,
        "full_semantic_v4": {"primary": {"answer_mode": {"generation": 0.395}}},
    }
    comparisons = {
        "structured_v5_vs_full_semantic_v4": {
            "macro_dataset_task_difference": 0.04,
            "paired_macro_dataset_task_bootstrap": {"ci95_lower": 0.01},
        }
    }
    routing = {
        "minimum_load": 0.2,
        "maximum_load": 0.3,
        "load_cv": 0.2,
        "normalized_entropy": 0.9,
        "task_expert_mutual_information": 0.002,
    }
    semantic = {
        "router_locked": True,
        "trainable_router_parameter_count": 0,
        "routing_noise_min": 0.0,
        "routing_noise_max": 0.0,
        "semantic_progress_min": 1.0,
        "semantic_progress_max": 1.0,
    }
    losses = {answer_v5.CANDIDATE_LABEL: 0.7, "full_semantic_v4": 0.8}
    rows = [{"prediction": "A"}]

    checks = answer_v5.decision_checks(
        protocol, metrics, comparisons, losses, routing, semantic, rows
    )
    assert all(checks.values())

    candidate["primary"]["answer_mode"]["numeric"] = 0.2
    checks = answer_v5.decision_checks(
        protocol, metrics, comparisons, losses, routing, semantic, rows
    )
    assert checks["structured_v5_numeric_floor"] is False
