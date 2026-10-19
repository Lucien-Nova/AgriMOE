#!/usr/bin/env python3
"""Aggregate the completed three-Seed AgroMind single-image evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


SEEDS = (20260891, 20260892, 20260893)
SUBSETS = ("as", "co", "gsr", "oc", "pdd", "pl", "vpr")
METRICS = ("exact_match", "token_f1", "rouge_l", "non_empty_rate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "sample_std": float(np.std(values, ddof=1)),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite aggregate report: {args.output}")

    reports: dict[str, dict[int, dict]] = {}
    files: dict[str, str] = {}
    for subset in SUBSETS:
        reports[subset] = {}
        for seed in SEEDS:
            path = args.input_dir / f"{subset}_seed_{seed}.json"
            report = json.loads(path.read_text())
            if report["seed"] != seed or report["sample_count"] != len(report["predictions"]):
                raise ValueError(f"incomplete or mismatched report: {path}")
            reports[subset][seed] = report
            files[str(path)] = sha256_file(path)

    per_subset = {}
    for subset in SUBSETS:
        per_subset[subset] = {
            "sample_count": reports[subset][SEEDS[0]]["sample_count"],
            "mean_loss": summary([reports[subset][seed]["mean_loss"] for seed in SEEDS]),
            "metrics": {
                metric: summary([reports[subset][seed]["metrics"][metric] for seed in SEEDS])
                for metric in METRICS
            },
        }

    per_seed = {}
    for seed in SEEDS:
        total = sum(reports[subset][seed]["sample_count"] for subset in SUBSETS)
        per_seed[str(seed)] = {
            "sample_count": total,
            "mean_loss": sum(
                reports[subset][seed]["mean_loss"] * reports[subset][seed]["sample_count"]
                for subset in SUBSETS
            ) / total,
            "metrics": {
                metric: sum(
                    reports[subset][seed]["metrics"][metric] * reports[subset][seed]["sample_count"]
                    for subset in SUBSETS
                ) / total
                for metric in METRICS
            },
        }

    aggregate = {
        "format_version": 1,
        "scope": "UFT AgroMind single-image zero-shot three-Seed aggregate",
        "seeds": list(SEEDS),
        "subsets": list(SUBSETS),
        "input_files": files,
        "per_subset": per_subset,
        "per_seed_weighted": per_seed,
        "overall_weighted": {
            "sample_count_per_seed": per_seed[str(SEEDS[0])]["sample_count"],
            "mean_loss": summary([per_seed[str(seed)]["mean_loss"] for seed in SEEDS]),
            "metrics": {
                metric: summary([per_seed[str(seed)]["metrics"][metric] for seed in SEEDS])
                for metric in METRICS
            },
        },
        "checkpoint_selection": "none",
    }
    atomic_write_json(args.output, aggregate)
    print(json.dumps(aggregate["overall_weighted"], indent=2))
    print(f"aggregate_sha256={sha256_file(args.output)}")


if __name__ == "__main__":
    main()
