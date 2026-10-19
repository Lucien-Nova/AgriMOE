from __future__ import annotations

from copy import deepcopy

from scripts.aggregate_stage3_revision4_paired_calibration import (
    expert_evidence,
    permutation_invariant_gate,
)
from scripts.aggregate_stage3_revision4_paired_formal import formal_gate

SEEDS = (20260861, 20260862, 20260863)


def route(load: list[float], entropy: float = 0.9) -> dict[str, object]:
    return {"expert_load": load, "normalized_entropy": entropy}


def calibration_summary(seed: int) -> dict[str, object]:
    """Create one Seed where expert zero is a valid spectral candidate."""

    baseline = {
        "task": {
            "rgb": {"mean_language_loss": 1.0, "routing": route([0.1, 0.3, 0.3, 0.3])},
            "msi": {"mean_language_loss": 1.0, "routing": route([0.4, 0.2, 0.2, 0.2])},
        }
    }
    evaluations = {"baseline": baseline}
    for expert in range(4):
        spectral_effect = 0.2 if expert == 0 else -0.01 * (expert + 1)
        rgb_effect = 0.01 if expert == 0 else 0.01 * expert
        evaluations[f"zero_expert_{expert}"] = {
            "task": {
                "rgb": {
                    "mean_language_loss": 1.0 + rgb_effect,
                    "routing": route([0.25] * 4),
                },
                "msi": {
                    "mean_language_loss": 1.0 + spectral_effect,
                    "routing": route([0.25] * 4),
                },
            }
        }
    return {"seed": seed, "evaluations": evaluations}


def formal_summary(seed: int, role: str) -> dict[str, object]:
    """Create a Formal summary satisfying every causal gate for expert zero."""

    baseline = {
        "task": {
            "rgb": {"mean_language_loss": 1.0, "routing": route([0.1, 0.3, 0.3, 0.3])},
            "msi": {"mean_language_loss": 1.0, "routing": route([0.4, 0.2, 0.2, 0.2])},
        }
    }
    summary = {
        "seed": seed,
        "model_role": role,
        "evaluations": {"baseline": baseline},
    }
    if role == "B0":
        return summary
    summary["evaluations"].update(
        {
            "zero_expert_0": {
                "task": {
                    "rgb": {"mean_language_loss": 1.01},
                    "msi": {"mean_language_loss": 1.20},
                }
            },
            "zero_expert_1": {
                "task": {
                    "rgb": {"mean_language_loss": 1.02},
                    "msi": {"mean_language_loss": 1.01},
                }
            },
            "random_routing": {
                "task": {
                    "rgb": {"mean_language_loss": 1.0},
                    "msi": {"mean_language_loss": 1.05},
                }
            },
            "swap_candidate_comparison": {
                "task": {
                    "rgb": {"mean_language_loss": 1.0},
                    "msi": {"mean_language_loss": 1.03},
                }
            },
        }
    )
    return summary


def test_calibration_freezes_permutation_invariant_functional_experts() -> None:
    summaries = [calibration_summary(seed) for seed in SEEDS]
    gate, evidence = permutation_invariant_gate(
        summaries,
        ("task",),
        "msi",
        minimum_effect=1e-4,
        minimum_eligible_seeds=2,
    )

    assert gate["passed"] is True
    assert gate["eligible_seed_count"] == 3
    assert all(
        record["candidate_expert"] == 0
        for record in gate["experts_by_seed"].values()
    )
    assert evidence[SEEDS[0]][0]["mean_zero_route_specificity"] > 0


def test_expert_evidence_rejects_positive_load_without_specificity() -> None:
    summary = calibration_summary(SEEDS[0])
    modified = deepcopy(summary)
    modified["evaluations"]["zero_expert_0"]["task"]["msi"][
        "mean_language_loss"
    ] = 1.0
    evidence = expert_evidence(modified, ("task",), "msi")

    assert evidence[0]["mean_load_shift_spectral_minus_rgb"] > 0
    assert evidence[0]["mean_zero_route_specificity"] < 0


def test_formal_gate_requires_candidate_damage_and_specificity() -> None:
    protocol = {
        "spectral_view": "msi",
        "tasks": {"formal": {"task": {"r4_task_id": 0, "pair_count": 1}}},
        "formal_gate": {
            "minimum_positive_effect": 1e-4,
            "maximum_r4_to_b0_spectral_loss_ratio": 1.05,
            "minimum_positive_specificity_seed_count": 2,
            "minimum_normalized_entropy": 0.5,
        },
    }
    b0 = formal_summary(SEEDS[0], "B0")
    r4 = [formal_summary(seed, "R4") for seed in SEEDS]
    experts = {
        str(seed): {"candidate_expert": 0, "comparison_expert": 1}
        for seed in SEEDS
    }

    checks, evidence = formal_gate(b0, r4, experts, protocol)

    assert all(checks.values())
    assert evidence["candidate_mean_specificity"] > 0
    assert evidence["candidate_mean_specificity"] > evidence[
        "comparison_mean_specificity"
    ]
