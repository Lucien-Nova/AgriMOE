from __future__ import annotations

from copy import deepcopy

import pytest

from scripts import evaluate_uft_r2s_w25_development_train_candidates_v7 as w25_v7


class Stage2:
    def __init__(self, sample_id: str) -> None:
        self.sample_id = sample_id


class Sample:
    def __init__(self, sample_id: str) -> None:
        self.stage2 = Stage2(sample_id)


class Contract:
    def __init__(self, answer_mode: str) -> None:
        self.answer_mode = answer_mode


def groups() -> dict:
    return {
        "EarthVQA::7::short": {},
        "WHU-Hi-HongHu::12::short": {},
    }


def test_preflight_selects_one_stable_sample_per_group() -> None:
    samples = [Sample("z"), Sample("b"), Sample("a")]
    metadata = [
        {"dataset": "WHU-Hi-HongHu", "task_id": 12},
        {"dataset": "EarthVQA", "task_id": 7},
        {"dataset": "EarthVQA", "task_id": 7},
    ]
    contracts = [Contract("short") for _ in samples]

    selected = w25_v7.select_preflight_positions(
        samples, metadata, contracts, groups()
    )

    assert selected == [2, 0]


def test_candidate_labels_are_renamed_without_changing_rows() -> None:
    source = {
        label: [{"sample_id": label}] for label in w25_v7.candidate_v7.METHOD_LABELS
    }

    renamed = w25_v7.rename_candidate_rows(source)

    assert set(renamed) == set(w25_v7.LABEL_MAP.values())
    assert renamed[w25_v7.PRIMARY_LABEL] is source["train_prior_050_v7"]
    with pytest.raises(ValueError, match="labels changed"):
        w25_v7.rename_candidate_rows({})


def test_aligned_prediction_equality_uses_raw_composite_rows() -> None:
    rows = [{"sample_id": "one", "reference": "yes", "prediction": "yes"}]

    assert w25_v7.aligned_predictions_equal(rows, deepcopy(rows))
    changed = deepcopy(rows)
    changed[0]["prediction"] = "no"
    assert not w25_v7.aligned_predictions_equal(rows, changed)
    assert not w25_v7.aligned_predictions_equal(rows, [])


def test_boundary_fails_closed() -> None:
    protocol = {
        "data_boundary": {
            "allowed_partitions": ["development"],
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_manifest_source": "train_only_frozen_audit",
            "formal_evaluation_authorized": False,
        }
    }
    w25_v7.validate_boundary(protocol)

    changed = deepcopy(protocol)
    changed["data_boundary"]["formal_test_forwards"] = 1
    with pytest.raises(PermissionError, match="non-Test boundary"):
        w25_v7.validate_boundary(changed)


def test_frozen_v7_validation_rejects_baseline_drift() -> None:
    row = {
        "sample_id": "one",
        "dataset": "EarthVQA",
        "task_category": "task_7",
        "answer_mode": "short",
        "reference": "yes",
        "prediction": "yes",
    }
    result = {
        "status": w25_v7.candidate_v7.EXPECTED_RESULT_STATUS,
        "structured_gate_passed": True,
        "sample_count": 1,
        "policy_audit": {
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        },
        "metrics": {
            "train_majority_v7": {"primary": {"macro_dataset_task": 0.5}}
        },
        "candidate_predictions": {
            label: [row] for label in w25_v7.candidate_v7.METHOD_LABELS
        },
        "composite_predictions": {
            label: [row]
            for label in (
                w25_v7.candidate_v7.BASELINE_LABEL,
                *w25_v7.candidate_v7.METHOD_LABELS,
            )
        },
    }
    w25_v7.validate_frozen_v7_result(
        result, expected_sample_count=1, expected_baseline=0.5
    )

    with pytest.raises(ValueError, match="baseline changed"):
        w25_v7.validate_frozen_v7_result(
            result, expected_sample_count=1, expected_baseline=0.6
        )
