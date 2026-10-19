from scripts.aggregate_stage2b_revision3_formal import (
    SEEDS,
    evaluate_acceptance,
    select_median_seed,
)


def make_records() -> dict[int, dict[str, object]]:
    return {
        seed: {
            "isolated_valid": True,
            "frozen_valid": True,
            "delta": delta,
            "retention_passed": True,
            "isolated_shared_identity": True,
            "frozen_shared_identity": True,
            "isolated_adapter_update": True,
            "frozen_adapter_zero": True,
            "isolated_buckets_complete": True,
            "frozen_buckets_complete": True,
            "isolated_generation_nonempty": True,
            "frozen_generation_nonempty": True,
            "sealed_test_consumed": False,
        }
        for seed, delta in zip(SEEDS, (0.01, 0.02, -0.001))
    }


def test_revision3_formal_acceptance_requires_paired_superiority() -> None:
    checks = evaluate_acceptance(make_records())

    assert all(checks.values())


def test_revision3_formal_acceptance_rejects_one_failed_retention() -> None:
    records = make_records()
    records[SEEDS[1]]["retention_passed"] = False

    assert not evaluate_acceptance(records)["all_isolated_retention_gates_pass"]


def test_revision3_formal_acceptance_rejects_frozen_adapter_drift() -> None:
    records = make_records()
    records[SEEDS[2]]["frozen_adapter_zero"] = False

    assert not evaluate_acceptance(records)["all_frozen_adapter_drifts_exactly_zero"]


def test_revision3_median_selection_does_not_choose_best_seed() -> None:
    scores = {SEEDS[0]: 0.70, SEEDS[1]: 0.74, SEEDS[2]: 0.72}

    assert select_median_seed(scores) == SEEDS[2]
