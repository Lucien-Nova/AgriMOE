from __future__ import annotations

from scripts.aggregate_stage2b_formal_seeds import (
    SEEDS,
    evaluate_acceptance,
    select_median_seed,
)


def make_records(deltas: tuple[float, float, float]) -> dict[int, dict[str, object]]:
    records = {}
    for seed, delta in zip(SEEDS, deltas):
        records[seed] = {
            "joint_score": 0.7 + delta,
            "frozen_score": 0.7,
            "joint_valid": True,
            "frozen_valid": True,
            "all_buckets_valid": True,
            "all_generation_outputs_nonempty": True,
            "retention_passed": True,
            "frozen_drift_zero": True,
            "joint_update_valid": True,
            "sealed_test_consumed": False,
        }
    return records


def test_stage2b_acceptance_requires_positive_mean_and_two_seeds() -> None:
    assert all(evaluate_acceptance(make_records((0.01, -0.001, 0.02))).values())

    checks = evaluate_acceptance(make_records((0.01, -0.02, 0.001)))

    assert checks["joint_minus_frozen_positive_in_at_least_two_seeds"]
    assert not checks["joint_minus_frozen_mean_strictly_positive"]


def test_stage2b_acceptance_rejects_failed_retention() -> None:
    records = make_records((0.01, 0.02, 0.03))
    records[SEEDS[1]]["retention_passed"] = False

    assert not evaluate_acceptance(records)["all_joint_retention_gates_pass"]


def test_stage2b_acceptance_rejects_semantically_empty_generation() -> None:
    records = make_records((0.01, 0.02, 0.03))
    records[SEEDS[1]]["all_generation_outputs_nonempty"] = False

    assert not evaluate_acceptance(records)[
        "all_generation_outputs_semantically_nonempty"
    ]


def test_stage2b_median_selection_never_chooses_best() -> None:
    scores = {SEEDS[0]: 0.70, SEEDS[1]: 0.73, SEEDS[2]: 0.71}

    assert select_median_seed(scores) == SEEDS[2]
