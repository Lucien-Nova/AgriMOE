from __future__ import annotations

from scripts.aggregate_stage3_revision6_development import (
    REGISTERED_SEEDS,
    SPECTRAL_VIEW,
    aggregate_summaries,
)


def cell(loss: float, e3: float) -> dict[str, object]:
    return {
        "mean_language_loss": loss,
        "mean_expert_probability": [0.25, 0.25, 0.25, e3],
        "routing": {"normalized_entropy": 0.9},
    }


def passing(seed: int, protocol: str) -> dict[str, object]:
    evaluations = {}
    for dataset, spectral_view in SPECTRAL_VIEW.items():
        evaluations[dataset] = {
            "r5_parent": {"rgb": cell(1.0, 0.2), spectral_view: cell(1.0, 0.2)},
            "baseline": {"rgb": cell(1.0, 0.2), spectral_view: cell(0.9, 0.3)},
            "zero_expert_3": {"rgb": cell(1.0001, 0.2), spectral_view: cell(1.0, 0.3)},
            "random_routing": {"rgb": cell(1.0, 0.2), spectral_view: cell(0.91, 0.3)},
            "swap_anchor_comparison": {"rgb": cell(1.0, 0.2), spectral_view: cell(0.9, 0.3)},
        }
    return {
        "seed": seed,
        "protocol_sha256": protocol,
        "passed": True,
        "generation": {"nonempty_rate": 1.0},
        "evaluations": evaluations,
        "rgb_retention": {"r5_parent": cell(1.0, 0.2), "baseline": cell(1.01, 0.2)},
    }


def test_revision6_aggregator_authorizes_only_all_seven_gates() -> None:
    protocol = "d" * 64
    report = aggregate_summaries(
        {seed: passing(seed, protocol) for seed in REGISTERED_SEEDS}, protocol
    )
    assert report["passed"] is True
    assert report["formal_authorized"] is True
    assert all(report["gates"].values())
