#!/usr/bin/env python3
"""Aggregate Stage 3 spectral intervention reports across fixed random seeds."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-report",
        action="append",
        required=True,
        metavar="SEED=PATH",
        help="Associate one explicit random seed with its intervention JSON report.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260724)
    return parser.parse_args()


def parse_seed_report(value: str) -> tuple[int, Path]:
    seed_text, separator, path_text = value.partition("=")
    if not separator or not seed_text or not path_text:
        raise ValueError(f"expected SEED=PATH, received {value!r}")
    return int(seed_text), Path(path_text)


def loss_delta(
    intervention: dict[str, Any], baseline: dict[str, Any], domain: str
) -> float:
    return float(intervention[domain]["loss"] - baseline[domain]["loss"])


def summarize_report(seed: int, path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text())
    baseline = report["baseline"]
    spectral_control_domain = report.get("spectral_control_domain", "control_rgb")
    causal_expert = int(report["causal_spectral_expert"])
    comparison_expert = int(report["comparison_expert"])
    dropped = report["interventions"][f"drop_expert_{causal_expert}"]
    randomized = report["interventions"]["random_routing"]
    swapped = report["interventions"][f"swap_{causal_expert}_{comparison_expert}"]
    drop_rgb = loss_delta(dropped, baseline, spectral_control_domain)
    drop_msi = loss_delta(dropped, baseline, "bigearthnet_msi")
    return {
        "seed": seed,
        "report": str(path),
        "router_preferred_msi_expert": int(report["router_preferred_msi_expert"]),
        "causal_spectral_expert": causal_expert,
        "comparison_expert": comparison_expert,
        "spectral_control_domain": spectral_control_domain,
        "router_matches_causal": bool(
            report["diagnostics"]["router_preferred_matches_causal_expert"]
        ),
        "development_gate_passed": bool(report["development_gate_passed"]),
        "formal_single_expert_gate_passed": bool(
            report["formal_single_expert_gate_passed"]
        ),
        "drop_rgb_loss_delta": drop_rgb,
        "drop_msi_loss_delta": drop_msi,
        # This paired domain contrast is the primary spectral-specific causal statistic.
        "drop_msi_minus_rgb_delta": drop_msi - drop_rgb,
        "random_rgb_loss_delta": loss_delta(
            randomized, baseline, spectral_control_domain
        ),
        "random_msi_loss_delta": loss_delta(randomized, baseline, "bigearthnet_msi"),
        "swap_rgb_loss_delta": loss_delta(swapped, baseline, spectral_control_domain),
        "swap_msi_loss_delta": loss_delta(swapped, baseline, "bigearthnet_msi"),
        "msi_routing_entropy": float(
            baseline["bigearthnet_msi"]["routing"]["normalized_entropy"]
        ),
    }


def bootstrap_mean_ci(
    values: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    if values.ndim != 1 or not len(values):
        raise ValueError("bootstrap values must be a non-empty one-dimensional array")
    if samples <= 0:
        raise ValueError("bootstrap sample count must be positive")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper)


def metric_summary(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "values": values,
        "mean": float(array.mean()),
        # A single run has no estimable between-seed variance.
        "sample_std": float(array.std(ddof=1)) if len(array) > 1 else None,
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def aggregate(
    runs: list[dict[str, Any]], bootstrap_samples: int, bootstrap_seed: int
) -> dict[str, Any]:
    if len(runs) < 2:
        raise ValueError("multi-seed aggregation requires at least two reports")
    seeds = [int(run["seed"]) for run in runs]
    if len(seeds) != len(set(seeds)):
        raise ValueError("seed identifiers must be unique")

    specificity = [float(run["drop_msi_minus_rgb_delta"]) for run in runs]
    ci_lower, ci_upper = bootstrap_mean_ci(
        np.asarray(specificity), bootstrap_samples, bootstrap_seed
    )
    router_ids = [int(run["router_preferred_msi_expert"]) for run in runs]
    causal_ids = [int(run["causal_spectral_expert"]) for run in runs]
    within_seed_matches = [bool(run["router_matches_causal"]) for run in runs]
    all_development = all(bool(run["development_gate_passed"]) for run in runs)
    all_strict = all(bool(run["formal_single_expert_gate_passed"]) for run in runs)
    all_random_msi_positive = all(float(run["random_msi_loss_delta"]) > 0 for run in runs)
    all_swap_msi_positive = all(float(run["swap_msi_loss_delta"]) > 0 for run in runs)
    no_collapse = all(float(run["msi_routing_entropy"]) >= 0.5 for run in runs)
    ci_excludes_zero = ci_lower > 0

    return {
        "format_version": 1,
        "scope": "three-seed development stability; not paper-scale evidence",
        "seed_count": len(runs),
        "seeds": seeds,
        "runs": runs,
        "identity": {
            "router_expert_counts": dict(sorted(Counter(router_ids).items())),
            "causal_expert_counts": dict(sorted(Counter(causal_ids).items())),
            "within_seed_match_count": sum(within_seed_matches),
            "within_seed_match_rate": float(np.mean(within_seed_matches)),
            "all_router_match_causal": all(within_seed_matches),
            "same_router_expert_across_seeds": len(set(router_ids)) == 1,
            "same_causal_expert_across_seeds": len(set(causal_ids)) == 1,
        },
        "metrics": {
            "drop_msi_minus_rgb_delta": {
                **metric_summary(specificity),
                "paired_seed_bootstrap_95_ci": [ci_lower, ci_upper],
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_seed": bootstrap_seed,
            },
            "random_msi_loss_delta": metric_summary(
                [float(run["random_msi_loss_delta"]) for run in runs]
            ),
            "swap_msi_loss_delta": metric_summary(
                [float(run["swap_msi_loss_delta"]) for run in runs]
            ),
            "msi_routing_entropy": metric_summary(
                [float(run["msi_routing_entropy"]) for run in runs]
            ),
        },
        "checks": {
            "all_development_gates_passed": all_development,
            "all_single_expert_gates_passed": all_strict,
            "all_router_preferred_match_causal": all(within_seed_matches),
            "spectral_specificity_ci_excludes_zero": ci_excludes_zero,
            "random_routing_increases_msi_loss_every_seed": all_random_msi_positive,
            "expert_swap_increases_msi_loss_every_seed": all_swap_msi_positive,
            "experts_do_not_collapse_every_seed": no_collapse,
        },
        "multiseed_stability_gate_passed": bool(
            all_development
            and all_strict
            and all(within_seed_matches)
            and ci_excludes_zero
            and all_random_msi_positive
            and all_swap_msi_positive
            and no_collapse
        ),
        "decision": (
            "stable development evidence"
            if all_development
            and all_strict
            and all(within_seed_matches)
            and ci_excludes_zero
            and all_random_msi_positive
            and all_swap_msi_positive
            and no_collapse
            else "stop: spectral expert identity and causal effect are not stable across seeds"
        ),
    }


def main() -> None:
    args = parse_args()
    seed_reports = [parse_seed_report(value) for value in args.seed_report]
    runs = [summarize_report(seed, path) for seed, path in seed_reports]
    report = aggregate(runs, args.bootstrap_samples, args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
