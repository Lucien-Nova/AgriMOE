from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w24_development_choice_v6 as choice_v6


def aligned_row(index: int, *, answer_mode: str = "generation") -> dict:
    return {
        "sample_id": f"sample-{index}",
        "dataset": "BigEarthNet-S2",
        "task_category": "task_6",
        "task_id": 6,
        "answer_mode": answer_mode,
        "prediction": "A",
        "reference": "A",
        "options": ["first", "second"] if answer_mode == "choice" else [],
        "valid_letters": ["A", "B"] if answer_mode == "choice" else [],
        "prompt_sha256": "prompt",
        "max_new_tokens": 4 if answer_mode == "choice" else 96,
    }


def frozen_v5_result() -> dict:
    rows = [aligned_row(index, answer_mode="choice" if index < 12 else "generation") for index in range(4867)]
    return {
        "format_version": 1,
        "status": choice_v6.FROZEN_V5_STATUS,
        "sample_count": 4867,
        "answer_mode_counts": {"choice": 12, "generation": 4855},
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
        },
        "predictions": {
            label: deepcopy(rows) for label in choice_v6.FROZEN_LABELS
        },
    }


def test_validate_frozen_v5_result_requires_identity_alignment_and_zero_test() -> None:
    result = frozen_v5_result()
    choice_v6.validate_frozen_v5_result(result)

    leaked = deepcopy(result)
    leaked["policy_audit"]["formal_test_forwards"] = 1
    with pytest.raises(ValueError, match="Test/update boundary"):
        choice_v6.validate_frozen_v5_result(leaked)

    changed = deepcopy(result)
    changed["predictions"]["structured_v5"][3]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="prompt/scorer contract differs"):
        choice_v6.validate_frozen_v5_result(changed)


def test_select_candidate_is_deterministic_and_validates_shapes() -> None:
    assert choice_v6.select_candidate(("A", "B"), (-1.0, -0.5)) == "B"
    assert choice_v6.select_candidate(("A", "B"), (-0.5, -0.5)) == "A"
    with pytest.raises(ValueError, match="matching non-empty"):
        choice_v6.select_candidate(("A",), ())


def test_decision_checks_require_primary_to_exceed_project_choice_sota() -> None:
    protocol = {
        "decision": {
            "project_choice_sota_primary": 0.25,
            "minimum_primary": 1 / 3,
        }
    }
    metrics = {
        choice_v6.PRIMARY_LABEL: {
            "primary": {"answer_mode": {"choice": 1 / 3}}
        }
    }
    rows = {
        choice_v6.PRIMARY_LABEL: [
            {"prediction": "A", "valid_letters": ["A", "B"]}
        ]
    }

    assert all(choice_v6.decision_checks(protocol, metrics, rows).values())

    tied = deepcopy(metrics)
    tied[choice_v6.PRIMARY_LABEL]["primary"]["answer_mode"]["choice"] = 0.25
    checks = choice_v6.decision_checks(protocol, tied, rows)
    assert checks["valid_letter_conditional_above_project_choice_sota"] is False
    assert checks["valid_letter_conditional_meets_frozen_floor"] is False
