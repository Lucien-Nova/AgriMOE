#!/usr/bin/env python3
"""Aggregate fixed-seed SICKLE Stage 3 causal reports without seed selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TASKS = ("crop", "transplant")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20260910)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10_000)
    return parser.parse_args()


def bootstrap_mean_interval(
    values: list[float], seed: int, repetitions: int
) -> list[float]:
    """Return a percentile CI over fixed experiment seeds, preserving all runs."""

    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2 or repetitions <= 0:
        raise ValueError("bootstrap aggregation requires at least two seeds and repetitions")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(repetitions, len(array)))
    means = array[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def metric_summary(
    values: list[float], seed: int, repetitions: int
) -> dict[str, Any]:
    return {
        "values": values,
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)),
        "seed_bootstrap_95_ci": bootstrap_mean_interval(values, seed, repetitions),
    }


def aggregate_reports(
    reports: list[dict[str, Any]], bootstrap_seed: int, repetitions: int
) -> dict[str, Any]:
    """Apply strict identity, causal, perturbation, collapse and retention gates."""

    if len(reports) != 3:
        raise ValueError("the pre-registered SICKLE stability gate requires exactly three seeds")
    seeds = [int(report["seed"]) for report in reports]
    if len(set(seeds)) != len(seeds):
        raise ValueError("each report must use a distinct seed")
    candidates = [
        int(report["expert_identity"]["router_preferred_msi_expert"])
        for report in reports
    ]
    causal_experts = [
        int(report["expert_identity"]["causal_spectral_expert"])
        for report in reports
    ]
    metric_groups: dict[str, list[float]] = {
        "candidate_load_shift": [],
        "control_retention_ratio": [],
    }
    for task in TASKS:
        metric_groups[f"{task}_specificity"] = []
        metric_groups[f"{task}_random_msi_delta"] = []
        metric_groups[f"{task}_swap_msi_delta"] = []
        metric_groups[f"{task}_msi_entropy"] = []
    for report, candidate in zip(reports, candidates):
        baseline = report["baseline"]
        interventions = report["interventions"]
        comparison = int(report["expert_identity"]["comparison_expert"])
        drop = interventions[f"drop_expert_{candidate}"]
        swap = interventions[f"swap_{candidate}_{comparison}"]
        random_routing = interventions["random_routing"]
        metric_groups["candidate_load_shift"].append(
            float(report["expert_identity"]["specialization_score_msi_minus_rgb"][candidate])
        )
        metric_groups["control_retention_ratio"].append(
            float(
                baseline["control_rgb"]["loss"]
                / report["pre_training_control_rgb"]["loss"]
            )
        )
        for task in TASKS:
            msi_domain = f"{task}_msi"
            rgb_domain = f"{task}_rgb"
            msi_drop = drop[msi_domain]["loss"] - baseline[msi_domain]["loss"]
            rgb_drop = drop[rgb_domain]["loss"] - baseline[rgb_domain]["loss"]
            metric_groups[f"{task}_specificity"].append(float(msi_drop - rgb_drop))
            metric_groups[f"{task}_random_msi_delta"].append(
                float(random_routing[msi_domain]["loss"] - baseline[msi_domain]["loss"])
            )
            metric_groups[f"{task}_swap_msi_delta"].append(
                float(swap[msi_domain]["loss"] - baseline[msi_domain]["loss"])
            )
            metric_groups[f"{task}_msi_entropy"].append(
                float(baseline[msi_domain]["routing"]["normalized_entropy"])
            )
    summaries = {
        name: metric_summary(values, bootstrap_seed + index, repetitions)
        for index, (name, values) in enumerate(metric_groups.items())
    }
    positive_ci_metrics = ["candidate_load_shift"]
    for task in TASKS:
        positive_ci_metrics.extend(
            (
                f"{task}_specificity",
                f"{task}_random_msi_delta",
                f"{task}_swap_msi_delta",
            )
        )
    checks = {
        "all_single_seed_gates_passed": all(
            bool(report["development_gate_passed"]) for report in reports
        ),
        "numeric_expert_identity_stable": len(set(candidates)) == 1,
        "router_matches_causal_in_all_seeds": candidates == causal_experts,
        "all_causal_metrics_positive_in_every_seed": all(
            all(value > 0 for value in metric_groups[name]) for name in positive_ci_metrics
        ),
        "all_causal_seed_ci_lower_bounds_positive": all(
            summaries[name]["seed_bootstrap_95_ci"][0] > 0
            for name in positive_ci_metrics
        ),
        "experts_do_not_collapse_in_any_seed": all(
            value >= 0.5
            for task in TASKS
            for value in metric_groups[f"{task}_msi_entropy"]
        ),
        "control_rgb_retained_in_all_seeds": all(
            value <= 1.10 for value in metric_groups["control_retention_ratio"]
        ),
    }
    return {
        "format_version": 1,
        "scope": "three-seed development stability; not paper-scale evidence",
        "seeds": seeds,
        "router_candidates": candidates,
        "causal_experts": causal_experts,
        "metrics": summaries,
        "checks": checks,
        "multiseed_development_gate_passed": all(checks.values()),
        "limitations": [
            "only three experiment seeds",
            "seed-bootstrap CI is not a validation-sample bootstrap CI",
            "each task has only twelve validation pairs",
            "language-generation quality remains a separate acceptance requirement",
        ],
    }


def main() -> None:
    args = parse_args()
    reports = [json.loads(path.read_text()) for path in args.reports]
    result = aggregate_reports(reports, args.bootstrap_seed, args.bootstrap_repetitions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
