#!/usr/bin/env python3
"""Apply the seven pre-registered Revision 6 Development gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file
try:
    from scripts.aggregate_stage3_revision5_development import finite_nested
    from scripts.evaluate_stage3_revision6_development import (
        REGISTERED_SEEDS,
        SPECTRAL_VIEW,
    )
except ModuleNotFoundError:
    from aggregate_stage3_revision5_development import finite_nested
    from evaluate_stage3_revision6_development import REGISTERED_SEEDS, SPECTRAL_VIEW


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def seed_dataset_metrics(summary: dict[str, Any], dataset: str) -> dict[str, float]:
    evaluations = summary["evaluations"][dataset]
    spectral_view = SPECTRAL_VIEW[dataset]
    baseline_spectral = evaluations["baseline"][spectral_view]
    baseline_rgb = evaluations["baseline"]["rgb"]
    parent_spectral = evaluations["r5_parent"][spectral_view]
    zero_spectral = evaluations["zero_expert_3"][spectral_view]
    zero_rgb = evaluations["zero_expert_3"]["rgb"]
    baseline_spectral_loss = baseline_spectral["mean_language_loss"]
    baseline_rgb_loss = baseline_rgb["mean_language_loss"]
    spectral_delta = zero_spectral["mean_language_loss"] - baseline_spectral_loss
    rgb_delta = zero_rgb["mean_language_loss"] - baseline_rgb_loss
    return {
        "spectral_rgb_e3_probability_shift": (
            baseline_spectral["mean_expert_probability"][3]
            - baseline_rgb["mean_expert_probability"][3]
        ),
        "zero_e3_spectral_loss_delta": spectral_delta,
        "zero_e3_rgb_loss_delta": rgb_delta,
        "zero_e3_specificity": spectral_delta - rgb_delta,
        "r6_r5_spectral_loss_ratio": baseline_spectral_loss / parent_spectral["mean_language_loss"],
        "random_spectral_loss_delta": (
            evaluations["random_routing"][spectral_view]["mean_language_loss"]
            - baseline_spectral_loss
        ),
        "swap_spectral_loss_delta": (
            evaluations["swap_anchor_comparison"][spectral_view]["mean_language_loss"]
            - baseline_spectral_loss
        ),
        "baseline_spectral_entropy": baseline_spectral["routing"]["normalized_entropy"],
        "baseline_rgb_entropy": baseline_rgb["routing"]["normalized_entropy"],
    }


def aggregate_summaries(
    summaries: dict[int, dict[str, Any]], protocol_sha256: str
) -> dict[str, Any]:
    if tuple(sorted(summaries)) != REGISTERED_SEEDS:
        raise ValueError("R6 aggregation requires exactly the three registered Seeds")
    per_seed = {}
    for seed in REGISTERED_SEEDS:
        summary = summaries[seed]
        if summary.get("seed") != seed or summary.get("protocol_sha256") != protocol_sha256:
            raise ValueError(f"R6 summary identity mismatch for Seed {seed}")
        datasets = {
            dataset: seed_dataset_metrics(summary, dataset) for dataset in SPECTRAL_VIEW
        }
        per_seed[str(seed)] = {
            "engineering_passed": summary.get("passed") is True,
            "generation_nonempty_rate": summary["generation"]["nonempty_rate"],
            "rgb_r6_r5_loss_ratio": (
                summary["rgb_retention"]["baseline"]["mean_language_loss"]
                / summary["rgb_retention"]["r5_parent"]["mean_language_loss"]
            ),
            "minimum_baseline_routing_entropy": min(
                value
                for metrics in datasets.values()
                for value in (
                    metrics["baseline_spectral_entropy"],
                    metrics["baseline_rgb_entropy"],
                )
            ),
            "datasets": datasets,
        }
    aggregate_datasets = {}
    for dataset in SPECTRAL_VIEW:
        records = [per_seed[str(seed)]["datasets"][dataset] for seed in REGISTERED_SEEDS]
        mean_random = sum(record["random_spectral_loss_delta"] for record in records) / 3
        mean_swap = sum(record["swap_spectral_loss_delta"] for record in records) / 3
        aggregate_datasets[dataset] = {
            "mean_spectral_rgb_e3_probability_shift": sum(
                record["spectral_rgb_e3_probability_shift"] for record in records
            )
            / 3,
            "zero_e3_specificity_winning_seed_count": sum(
                record["zero_e3_spectral_loss_delta"] > 0.0
                and record["zero_e3_specificity"] > 1e-4
                for record in records
            ),
            "mean_r6_r5_spectral_loss_ratio": sum(
                record["r6_r5_spectral_loss_ratio"] for record in records
            )
            / 3,
            "mean_random_spectral_loss_delta": mean_random,
            "mean_swap_spectral_loss_delta": mean_swap,
            "random_or_swap_damage": max(mean_random, mean_swap),
        }
    gates = {
        "G1_integrity_and_parameter_scope": all(
            per_seed[str(seed)]["engineering_passed"] for seed in REGISTERED_SEEDS
        ),
        "G2_finite_complete_noncollapsed_nonempty": finite_nested(per_seed)
        and all(
            per_seed[str(seed)]["generation_nonempty_rate"] > 0.0
            and per_seed[str(seed)]["minimum_baseline_routing_entropy"] >= 0.5
            for seed in REGISTERED_SEEDS
        ),
        "G3_rgb_retention": all(
            per_seed[str(seed)]["rgb_r6_r5_loss_ratio"] <= 1.05
            for seed in REGISTERED_SEEDS
        ),
        "G4_positive_spectral_e3_shift": all(
            report["mean_spectral_rgb_e3_probability_shift"] > 0.0
            for report in aggregate_datasets.values()
        ),
        "G5_zero_e3_specificity": all(
            report["zero_e3_specificity_winning_seed_count"] >= 2
            for report in aggregate_datasets.values()
        ),
        "G6_r5_spectral_noninferiority": all(
            report["mean_r6_r5_spectral_loss_ratio"] <= 1.05
            for report in aggregate_datasets.values()
        ),
        "G7_random_or_swap_damage": all(
            report["random_or_swap_damage"] >= 1e-4
            for report in aggregate_datasets.values()
        ),
    }
    return {
        "format_version": 1,
        "stage": "Stage 3 Revision 6 Development acceptance aggregation",
        "protocol_sha256": protocol_sha256,
        "registered_seeds": list(REGISTERED_SEEDS),
        "per_seed": per_seed,
        "datasets": aggregate_datasets,
        "gates": gates,
        "passed": all(gates.values()),
        "formal_authorized": all(gates.values()),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing repeated R6 aggregation: {args.output}")
    summaries = {
        seed: json.loads(
            (args.development_root / f"seed_{seed}" / "development_summary.json").read_text()
        )
        for seed in REGISTERED_SEEDS
    }
    report = aggregate_summaries(summaries, sha256_file(args.protocol))
    report["source_summaries"] = {
        str(seed): {
            "path": str(
                (args.development_root / f"seed_{seed}" / "development_summary.json").resolve()
            ),
            "sha256": sha256_file(
                args.development_root / f"seed_{seed}" / "development_summary.json"
            ),
        }
        for seed in REGISTERED_SEEDS
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise RuntimeError("R6 Development failed one or more pre-registered gates")


if __name__ == "__main__":
    main()
