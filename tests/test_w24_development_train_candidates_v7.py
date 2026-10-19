from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7


def candidate_audit() -> dict:
    return {
        "format_version": 1,
        "status": "W24_V7_TRAIN_ONLY_CANDIDATE_AUDIT_COMPLETED",
        "audit_passed": True,
        "policy_audit": {
            "candidate_construction_partition": "train",
            "development_usage": "coverage_audit_only",
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        },
        "candidate_audit": {
            "split_audit": {
                "sample_id_overlap_count": 0,
                "candidate_construction_partition": "train",
            },
            "groups": [
                {
                    "key": "EarthVQA::7::short",
                    "eligible_for_candidate_decoding": True,
                    "development_coverage": 1.0,
                    "development_missing_reference_hashes": [],
                    "train_candidate_count": 2,
                    "train_candidates": [
                        {"answer": "no", "count": 2},
                        {"answer": "yes", "count": 8},
                    ],
                }
            ],
        },
    }


def test_eligible_candidate_groups_require_train_only_complete_coverage() -> None:
    groups = candidate_v7.eligible_candidate_groups(candidate_audit())
    assert list(groups) == ["EarthVQA::7::short"]

    incomplete = candidate_audit()
    incomplete["candidate_audit"]["groups"][0]["development_coverage"] = 0.9
    with pytest.raises(ValueError, match="complete Train coverage"):
        candidate_v7.eligible_candidate_groups(incomplete)


def test_prior_adjustment_and_composition_are_deterministic() -> None:
    adjusted = candidate_v7.prior_adjusted_scores(
        (-1.0, -1.0), (1, 9), weight=0.5
    )
    assert adjusted[1] > adjusted[0]

    base = [
        {"sample_id": "one", "prediction": "old"},
        {"sample_id": "two", "prediction": "old"},
    ]
    composed = candidate_v7.compose_rows(
        base, ([{"sample_id": "two", "prediction": "new"}],)
    )
    assert [row["prediction"] for row in composed] == ["old", "new"]
    with pytest.raises(ValueError, match="duplicate composite replacement"):
        candidate_v7.compose_rows(
            base,
            (
                [{"sample_id": "two", "prediction": "first"}],
                [{"sample_id": "two", "prediction": "second"}],
            ),
        )


def test_progress_identity_rejects_changed_sequence_and_misaligned_rows() -> None:
    identity = candidate_v7.progress_identity(
        protocol_sha256="protocol",
        checkpoint_sha256="checkpoint",
        candidate_audit_sha256="manifest",
        sequence_rows=("one", "two"),
        batch_size=4,
    )
    state = candidate_v7.empty_progress_state(identity)
    candidate_v7.validate_progress_state(state, identity)

    changed = {**identity, "sequence_sha256": "changed"}
    with pytest.raises(ValueError, match="resume identity mismatch"):
        candidate_v7.validate_progress_state(state, changed)

    state["next_sequence_index"] = 1
    with pytest.raises(ValueError, match="rows are misaligned"):
        candidate_v7.validate_progress_state(state, identity)


def test_decision_checks_require_every_remaining_structured_floor() -> None:
    protocol = {
        "decision": {
            "minimum_macro_dataset_task_primary": 0.28,
            "minimum_bootstrap_ci95_lower_vs_v4": 0.0,
            "minimum_choice_primary": 1 / 3,
            "minimum_numeric_primary": 0.3,
            "minimum_numeric_range_primary": 0.38,
            "minimum_short_primary": 0.09,
        }
    }
    metrics = {
        candidate_v7.PRIMARY_LABEL: {
            "primary": {
                "macro_dataset_task": 0.31,
                "answer_mode": {
                    "choice": 0.5,
                    "generation": 0.4,
                    "numeric": 0.4,
                    "numeric_range": 0.5,
                    "short": 0.2,
                },
            }
        }
    }
    comparisons = {
        f"{candidate_v7.PRIMARY_LABEL}_vs_full_semantic_v4": {
            "paired_macro_dataset_task_bootstrap": {"ci95_lower": 0.01}
        }
    }
    rows = [{"prediction": "yes", "train_candidates": ["no", "yes"]}]
    inherited_names = (
        "structured_v5_generation_noninferior",
        "structured_v5_language_loss_not_above_v4",
        "structured_v5_minimum_expert_load",
        "structured_v5_maximum_expert_load",
        "structured_v5_load_cv",
        "structured_v5_normalized_entropy",
        "structured_v5_task_mi",
        "structured_v5_router_frozen_and_deterministic",
    )
    inherited = {name: True for name in inherited_names}

    checks = candidate_v7.decision_checks(
        protocol, metrics, comparisons, rows, inherited
    )
    assert all(checks.values())

    failing = deepcopy(metrics)
    failing[candidate_v7.PRIMARY_LABEL]["primary"]["answer_mode"]["short"] = 0.08
    checks = candidate_v7.decision_checks(
        protocol, failing, comparisons, rows, inherited
    )
    assert checks["short_floor"] is False
