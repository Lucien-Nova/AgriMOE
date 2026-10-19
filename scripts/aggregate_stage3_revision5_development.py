#!/usr/bin/env python3
"""Apply every pre-registered Stage 3 Revision 5 Development acceptance gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file


REGISTERED_SEEDS = (20260861, 20260862, 20260863)
SPECTRAL_VIEW = {
    "BigEarthNet-S2": "msi",
    "SICKLE": "msi",
    "WHU-Hi-HongHu": "hsi",
}
SPECTRAL_EXPERT_INDEX = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def finite_nested(value: Any) -> bool:
    """Return whether every numeric leaf is finite."""

    if isinstance(value, dict):
        return all(finite_nested(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_nested(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def dataset_seed_metrics(summary: dict[str, Any], dataset: str) -> dict[str, float]:
    """Calculate one Seed's pre-registered causal effects for one dataset."""

    evaluations = summary["evaluations"][dataset]
    spectral_view = SPECTRAL_VIEW[dataset]
    baseline_spectral = evaluations["baseline"][spectral_view]
    baseline_rgb = evaluations["baseline"]["rgb"]
    parent_spectral = evaluations["r4_parent"][spectral_view]
    zero_spectral = evaluations["zero_expert_3"][spectral_view]
    zero_rgb = evaluations["zero_expert_3"]["rgb"]
    random_spectral = evaluations["random_routing"][spectral_view]
    swap_spectral = evaluations["swap_anchor_comparison"][spectral_view]

    baseline_spectral_loss = baseline_spectral["mean_language_loss"]
    baseline_rgb_loss = baseline_rgb["mean_language_loss"]
    zero_spectral_delta = (
        zero_spectral["mean_language_loss"] - baseline_spectral_loss
    )
    zero_rgb_delta = zero_rgb["mean_language_loss"] - baseline_rgb_loss
    return {
        "spectral_rgb_e3_probability_shift": (
            baseline_spectral["mean_expert_probability"][SPECTRAL_EXPERT_INDEX]
            - baseline_rgb["mean_expert_probability"][SPECTRAL_EXPERT_INDEX]
        ),
        "zero_e3_spectral_loss_delta": zero_spectral_delta,
        "zero_e3_rgb_loss_delta": zero_rgb_delta,
        "zero_e3_specificity": zero_spectral_delta - zero_rgb_delta,
        "r5_r4_spectral_loss_ratio": (
            baseline_spectral_loss / parent_spectral["mean_language_loss"]
        ),
        "random_spectral_loss_delta": (
            random_spectral["mean_language_loss"] - baseline_spectral_loss
        ),
        "swap_spectral_loss_delta": (
            swap_spectral["mean_language_loss"] - baseline_spectral_loss
        ),
        "baseline_spectral_entropy": baseline_spectral["routing"][
            "normalized_entropy"
        ],
        "baseline_rgb_entropy": baseline_rgb["routing"]["normalized_entropy"],
    }


def corrected_engineering_passed(summary: dict[str, Any]) -> bool:
    """Validate metrics while accepting the documented legacy zero-count schema bug."""

    checks = summary.get("engineering_checks", {})
    required_true = (
        "parent_load_complete",
        "r5_exact_load",
        "all_parameters_frozen",
        "all_metrics_finite",
        "development_pair_counts_exact",
        "rgb_development_count_exact",
        "no_training_or_backward",
        "consumed_formal_not_used",
    )
    booleans_pass = all(checks.get(name) is True for name in required_true)
    formal_unused = checks.get("bigearthnet_formal_not_used") is True or (
        checks.get("bigearthnet_formal_forward_count") == 0
    )
    return booleans_pass and formal_unused


def aggregate_summaries(
    summaries: dict[int, dict[str, Any]], protocol_sha256: str
) -> dict[str, Any]:
    """Aggregate three frozen Development runs without changing registered thresholds."""

    if tuple(sorted(summaries)) != REGISTERED_SEEDS:
        raise ValueError("Development aggregation requires exactly the three registered Seeds")
    per_seed: dict[str, Any] = {}
    for seed in REGISTERED_SEEDS:
        summary = summaries[seed]
        if summary.get("seed") != seed:
            raise ValueError(f"Development summary Seed mismatch for {seed}")
        if summary.get("protocol_sha256") != protocol_sha256:
            raise ValueError(f"Development protocol SHA-256 mismatch for {seed}")
        rgb = summary["rgb_retention"]
        seed_metrics = {
            "source_summary_passed": summary.get("passed") is True,
            "engineering_passed": corrected_engineering_passed(summary),
            "legacy_zero_count_schema_corrected": (
                summary.get("passed") is False
                and summary.get("engineering_checks", {}).get(
                    "bigearthnet_formal_forward_count"
                )
                == 0
                and corrected_engineering_passed(summary)
            ),
            "training_auxiliary_loss_applied": summary.get(
                "training_authorization", {}
            ).get("auxiliary_loss_applied")
            is True,
            "generation_nonempty_rate": summary.get(
                "training_authorization", {}
            ).get("generation_nonempty_rate", 0.0),
            "rgb_r5_r4_loss_ratio": (
                rgb["baseline"]["mean_language_loss"]
                / rgb["r4_parent"]["mean_language_loss"]
            ),
            "datasets": {
                dataset: dataset_seed_metrics(summary, dataset)
                for dataset in SPECTRAL_VIEW
            },
        }
        entropy_values = [
            metric
            for dataset_metrics in seed_metrics["datasets"].values()
            for metric in (
                dataset_metrics["baseline_spectral_entropy"],
                dataset_metrics["baseline_rgb_entropy"],
            )
        ]
        seed_metrics["minimum_baseline_routing_entropy"] = min(entropy_values)
        per_seed[str(seed)] = seed_metrics

    datasets: dict[str, Any] = {}
    for dataset in SPECTRAL_VIEW:
        records = [per_seed[str(seed)]["datasets"][dataset] for seed in REGISTERED_SEEDS]
        zero_wins = sum(
            record["zero_e3_spectral_loss_delta"] > 0.0
            and record["zero_e3_specificity"] > 1e-4
            for record in records
        )
        mean_random_delta = sum(
            record["random_spectral_loss_delta"] for record in records
        ) / len(records)
        mean_swap_delta = sum(
            record["swap_spectral_loss_delta"] for record in records
        ) / len(records)
        datasets[dataset] = {
            "mean_spectral_rgb_e3_probability_shift": sum(
                record["spectral_rgb_e3_probability_shift"] for record in records
            )
            / len(records),
            "zero_e3_specificity_winning_seed_count": zero_wins,
            "mean_r5_r4_spectral_loss_ratio": sum(
                record["r5_r4_spectral_loss_ratio"] for record in records
            )
            / len(records),
            "mean_random_spectral_loss_delta": mean_random_delta,
            "mean_swap_spectral_loss_delta": mean_swap_delta,
            "random_or_swap_damage": max(mean_random_delta, mean_swap_delta),
        }

    gates = {
        "G1_integrity_and_parameter_scope": all(
            per_seed[str(seed)]["engineering_passed"]
            and per_seed[str(seed)]["training_auxiliary_loss_applied"]
            for seed in REGISTERED_SEEDS
        ),
        "G2_finite_complete_noncollapsed_nonempty": (
            finite_nested(per_seed)
            and all(
                per_seed[str(seed)]["generation_nonempty_rate"] > 0.0
                and per_seed[str(seed)]["minimum_baseline_routing_entropy"] >= 0.5
                for seed in REGISTERED_SEEDS
            )
        ),
        "G3_rgb_retention": all(
            per_seed[str(seed)]["rgb_r5_r4_loss_ratio"] <= 1.05
            for seed in REGISTERED_SEEDS
        ),
        "G4_positive_spectral_e3_shift": all(
            report["mean_spectral_rgb_e3_probability_shift"] > 0.0
            for report in datasets.values()
        ),
        "G5_zero_e3_specificity": all(
            report["zero_e3_specificity_winning_seed_count"] >= 2
            for report in datasets.values()
        ),
        "G6_r4_spectral_noninferiority": all(
            report["mean_r5_r4_spectral_loss_ratio"] <= 1.05
            for report in datasets.values()
        ),
        "G7_random_or_swap_damage": all(
            report["random_or_swap_damage"] >= 1e-4
            for report in datasets.values()
        ),
    }
    return {
        "format_version": 1,
        "stage": "Stage 3 Revision 5 Development acceptance aggregation",
        "protocol_sha256": protocol_sha256,
        "registered_seeds": list(REGISTERED_SEEDS),
        "per_seed": per_seed,
        "datasets": datasets,
        "gates": gates,
        "passed": all(gates.values()),
        "formal_authorized": all(gates.values()),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing repeated Development aggregation: {args.output}")
    summaries = {}
    source_summaries = {}
    for seed in REGISTERED_SEEDS:
        path = args.development_root / f"seed_{seed}" / "development_summary.json"
        summaries[seed] = json.loads(path.read_text())
        source_summaries[str(seed)] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }
    report = aggregate_summaries(summaries, sha256_file(args.protocol))
    # The source files remain immutable; this records exactly which results were aggregated.
    report["source_summaries"] = source_summaries
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("R5 Development failed one or more pre-registered gates")


if __name__ == "__main__":
    main()
