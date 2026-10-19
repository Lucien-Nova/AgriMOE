#!/usr/bin/env python3
"""Aggregate the one-time three-Seed UFT spectral holdout reports."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    reports = [json.loads((args.input_dir / f"seed_{seed}.json").read_text()) for seed in (20260891, 20260892, 20260893)]
    names = tuple(reports[0]["checks"])
    causal_names = tuple(reports[0]["causal"])
    aggregate = {
        "format_version": 1,
        "scope": "one-time UFT spectral independent holdout aggregate",
        "seeds": [report["seed"] for report in reports],
        "check_pass_counts": {name: sum(bool(report["checks"][name]) for report in reports) for name in names},
        "causal_statistics": {
            name: {
                "mean": statistics.fmean(float(report["causal"][name]) for report in reports),
                "sample_std": statistics.stdev(float(report["causal"][name]) for report in reports),
            }
            for name in causal_names
        },
        "baseline_statistics": {
            domain: {
                metric: {
                    "mean": statistics.fmean(float(report["results"]["baseline"][domain][metric]) for report in reports),
                    "sample_std": statistics.stdev(float(report["results"]["baseline"][domain][metric]) for report in reports),
                }
                for metric in ("loss", "token_f1", "exact_match")
            }
            for domain in ("rgb", "msi")
        },
        "all_registered_checks_pass": all(all(report["checks"].values()) for report in reports),
        "decision": "UFT_SPECTRAL_SPECIFICITY_NOT_SUPPORTED" if not all(report["checks"]["zero_e3_is_spectral_specific"] for report in reports) else "UFT_SPECTRAL_HOLDOUT_PASS",
        "retraining_from_holdout_forbidden": True,
    }
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
