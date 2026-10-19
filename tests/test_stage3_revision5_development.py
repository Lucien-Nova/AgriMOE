from __future__ import annotations

from copy import deepcopy

from scripts.aggregate_stage3_revision5_development import (
    REGISTERED_SEEDS,
    SPECTRAL_VIEW,
    aggregate_summaries,
)


def evaluation_cell(loss: float, e3_probability: float) -> dict[str, object]:
    """Build one compact evaluator cell with a valid expert distribution."""

    return {
        "mean_language_loss": loss,
        "mean_expert_probability": [0.25, 0.25, 0.25, e3_probability],
        "routing": {"normalized_entropy": 0.9},
    }


def passing_summary(seed: int, protocol_sha256: str) -> dict[str, object]:
    evaluations = {}
    for dataset, spectral_view in SPECTRAL_VIEW.items():
        baseline = {
            "rgb": evaluation_cell(1.0, 0.20),
            spectral_view: evaluation_cell(1.0, 0.30),
        }
        evaluations[dataset] = {
            "baseline": baseline,
            "r4_parent": {
                "rgb": evaluation_cell(1.0, 0.20),
                spectral_view: evaluation_cell(1.0, 0.20),
            },
            "zero_expert_3": {
                "rgb": evaluation_cell(1.0001, 0.20),
                spectral_view: evaluation_cell(1.0010, 0.30),
            },
            "random_routing": {
                "rgb": evaluation_cell(1.0, 0.20),
                spectral_view: evaluation_cell(1.0002, 0.30),
            },
            "swap_anchor_comparison": {
                "rgb": evaluation_cell(1.0, 0.20),
                spectral_view: evaluation_cell(1.0, 0.30),
            },
        }
    return {
        "seed": seed,
        "protocol_sha256": protocol_sha256,
        "passed": True,
        "training_authorization": {
            "auxiliary_loss_applied": True,
            "generation_nonempty_rate": 1.0,
        },
        "engineering_checks": {
            "parent_load_complete": True,
            "r5_exact_load": True,
            "all_parameters_frozen": True,
            "all_metrics_finite": True,
            "development_pair_counts_exact": True,
            "rgb_development_count_exact": True,
            "no_training_or_backward": True,
            "bigearthnet_formal_not_used": True,
            "consumed_formal_not_used": True,
        },
        "evaluations": evaluations,
        "rgb_retention": {
            "r4_parent": evaluation_cell(1.0, 0.20),
            "baseline": evaluation_cell(1.01, 0.20),
        },
    }


def test_revision5_development_aggregator_passes_all_registered_gates() -> None:
    protocol_sha256 = "a" * 64
    summaries = {
        seed: passing_summary(seed, protocol_sha256) for seed in REGISTERED_SEEDS
    }

    report = aggregate_summaries(summaries, protocol_sha256)

    assert report["passed"] is True
    assert report["formal_authorized"] is True
    assert all(report["gates"].values())


def test_revision5_development_aggregator_blocks_failed_zero_specificity() -> None:
    protocol_sha256 = "b" * 64
    summaries = {
        seed: passing_summary(seed, protocol_sha256) for seed in REGISTERED_SEEDS
    }
    for seed in REGISTERED_SEEDS[:2]:
        summary = deepcopy(summaries[seed])
        for dataset, spectral_view in SPECTRAL_VIEW.items():
            summary["evaluations"][dataset]["zero_expert_3"][spectral_view][
                "mean_language_loss"
            ] = 1.0
        summaries[seed] = summary

    report = aggregate_summaries(summaries, protocol_sha256)

    assert report["gates"]["G5_zero_e3_specificity"] is False
    assert report["passed"] is False
    assert report["formal_authorized"] is False


def test_revision5_development_aggregator_corrects_legacy_zero_count_schema() -> None:
    protocol_sha256 = "c" * 64
    summaries = {
        seed: passing_summary(seed, protocol_sha256) for seed in REGISTERED_SEEDS
    }
    for summary in summaries.values():
        summary["passed"] = False
        checks = summary["engineering_checks"]
        checks.pop("bigearthnet_formal_not_used")
        checks["bigearthnet_formal_forward_count"] = 0

    report = aggregate_summaries(summaries, protocol_sha256)

    assert report["gates"]["G1_integrity_and_parameter_scope"] is True
    assert all(
        record["legacy_zero_count_schema_corrected"]
        for record in report["per_seed"].values()
    )
