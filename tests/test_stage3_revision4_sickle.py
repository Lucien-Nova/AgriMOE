from __future__ import annotations

from scripts.aggregate_stage3_revision4_sickle_calibration import (
    calibration_gate,
    choose_expert,
    permutation_invariant_calibration_gate,
)
from scripts.aggregate_stage3_revision4_sickle_formal import formal_gate


def _calibration_summary(seed: int, candidate: int = 2) -> dict:
    evaluations = {"baseline": {}, **{f"zero_expert_{index}": {} for index in range(4)}}
    for intervention in evaluations:
        for task in ("crop", "transplant"):
            evaluations[intervention][task] = {}
            for view in ("rgb", "msi"):
                load = [0.25] * 4
                if view == "msi":
                    load[candidate] += 0.05
                    load[(candidate + 1) % 4] -= 0.05
                loss = 1.0
                if intervention == f"zero_expert_{candidate}":
                    loss += 0.03 if view == "msi" else 0.005
                evaluations[intervention][task][view] = {
                    "mean_language_loss": loss,
                    "routing": {"expert_load": load},
                }
    return {"seed": seed, "evaluations": evaluations}


def _formal_summary(seed: int, candidate: int = 2, comparison: int = 0) -> dict:
    interventions = (
        "baseline",
        f"zero_expert_{candidate}",
        f"zero_expert_{comparison}",
        "random_routing",
        "swap_candidate_comparison",
    )
    evaluations = {}
    for intervention in interventions:
        evaluations[intervention] = {}
        for task in ("crop", "transplant"):
            evaluations[intervention][task] = {}
            for view in ("rgb", "msi"):
                loss = 1.0
                if intervention == f"zero_expert_{candidate}":
                    loss += 0.03 if view == "msi" else 0.005
                elif intervention == f"zero_expert_{comparison}":
                    loss += 0.004 if view == "msi" else 0.003
                elif intervention == "random_routing" and view == "msi":
                    loss += 0.02
                elif intervention == "swap_candidate_comparison" and view == "msi":
                    loss += 0.01
                evaluations[intervention][task][view] = {
                    "mean_language_loss": loss,
                    "routing": {"normalized_entropy": 0.9},
                }
    return {"seed": seed, "evaluations": evaluations}


def test_choose_expert_uses_positive_load_and_specificity() -> None:
    evidence = {
        0: {"mean_load_shift_msi_minus_rgb": 0.2, "mean_zero_route_specificity": 0.01},
        1: {"mean_load_shift_msi_minus_rgb": -0.1, "mean_zero_route_specificity": 0.5},
        2: {"mean_load_shift_msi_minus_rgb": 0.3, "mean_zero_route_specificity": 0.04},
        3: {"mean_load_shift_msi_minus_rgb": 0.1, "mean_zero_route_specificity": -0.1},
    }
    candidate, comparison, eligible = choose_expert(evidence, 1e-4)
    assert candidate == 2
    assert comparison == 3
    assert eligible == [0, 2]


def test_calibration_gate_requires_two_seed_identity_agreement() -> None:
    summaries = [_calibration_summary(seed) for seed in (20260861, 20260862, 20260863)]
    gate, aggregate, seed_candidates = calibration_gate(summaries, 1e-4, 2)
    assert gate["passed"] is True
    assert gate["candidate_expert"] == 2
    assert aggregate[2]["mean_zero_route_specificity"] > 0
    assert set(seed_candidates.values()) == {2}


def test_permutation_invariant_gate_accepts_two_functional_seed_candidates() -> None:
    summaries = [
        _calibration_summary(20260861, candidate=0),
        _calibration_summary(20260862, candidate=1),
        _calibration_summary(20260863, candidate=2),
    ]
    gate, _ = permutation_invariant_calibration_gate(summaries, 1e-4, 2)
    assert gate["passed"] is True
    assert {
        seed: record["candidate_expert"]
        for seed, record in gate["experts_by_seed"].items()
    } == {"20260861": 0, "20260862": 1, "20260863": 2}


def test_formal_gate_accepts_specific_causal_damage() -> None:
    b0 = _formal_summary(20260861)
    r4 = [_formal_summary(seed) for seed in (20260861, 20260862, 20260863)]
    protocol = {
        "formal_gate": {
            "minimum_positive_effect": 1e-4,
            "maximum_r4_to_b0_msi_loss_ratio": 1.05,
            "minimum_positive_specificity_seed_count": 2,
            "minimum_normalized_entropy": 0.5,
        }
    }
    experts_by_seed = {
        str(seed): {"candidate_expert": 2, "comparison_expert": 0}
        for seed in (20260861, 20260862, 20260863)
    }
    checks, evidence = formal_gate(b0, r4, experts_by_seed, protocol)
    assert all(checks.values())
    assert evidence["candidate_mean_specificity"] > evidence["comparison_mean_specificity"]
