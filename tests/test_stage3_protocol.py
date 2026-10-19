import pytest

from scripts.train_stage3_moe_acceptance import (
    aggregate_seed_results,
    assess_fair_gate,
    bootstrap_mean_interval,
    combine_fair_summaries,
)


def make_result(mode: str, token_f1: float, task_mi: float = 0.0) -> dict:
    validation = {
        "loss": 1.0,
        "token_f1": token_f1,
        "rouge_l": token_f1,
    }
    if mode != "dense":
        validation["routing"] = {
            "normalized_entropy": 0.95,
            "task_expert_mutual_information": task_mi,
            "concept_expert_mutual_information": task_mi,
        }
    return {"mode": mode, "validation": validation}


def test_bootstrap_interval_contains_identical_value() -> None:
    assert bootstrap_mean_interval([0.4, 0.4, 0.4]) == pytest.approx((0.4, 0.4))


def test_fair_gate_uses_paired_seed_comparison() -> None:
    runs = []
    for seed, offset in enumerate((0.00, 0.01, -0.01)):
        runs.append(
            {
                "seed": seed,
                "results": [
                    make_result("dense", 0.20 + offset),
                    make_result("standard_moe", 0.30 + offset, task_mi=0.01),
                    make_result("full_semantic_moe", 0.35 + offset, task_mi=0.03),
                ],
            }
        )

    aggregate = aggregate_seed_results(runs)
    gate = assess_fair_gate(aggregate)

    assert aggregate["paired_semantic_minus_standard"]["values"] == pytest.approx(
        [0.05, 0.05, 0.05]
    )
    assert gate["passed"]


def test_parallel_seed_summaries_combine_without_duplicate_seeds() -> None:
    summaries = []
    for seed in (0, 1, 2):
        summaries.append(
            {
                "protocol": {"seeds": [seed], "shared_standard_initialization": True},
                "seed_results": [
                    {
                        "seed": seed,
                        "results": [
                            make_result("dense", 0.2),
                            make_result("standard_moe", 0.3, task_mi=0.01),
                            make_result("full_semantic_moe", 0.35, task_mi=0.03),
                        ],
                    }
                ],
            }
        )

    combined = combine_fair_summaries(summaries)

    assert combined["protocol"]["seeds"] == [0, 1, 2]
    assert combined["protocol"]["parallel_seed_jobs_combined"]
    assert combined["gate"]["passed"]
