#!/usr/bin/env python3
"""Aggregate completed Stage-4 v8 answer-mode reports across the frozen seeds."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

SEEDS = (20260731, 20260801, 20260802)


def aggregate_leaf(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    margin = 4.303 * std / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "mean": mean,
        "sample_std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def aggregate_tree(values: list[Any], path: str = "metrics") -> Any:
    first = values[0]
    if isinstance(first, dict):
        if any(not isinstance(value, dict) or set(value) != set(first) for value in values):
            raise ValueError(f"metric schema mismatch at {path}")
        return {
            key: aggregate_tree([value[key] for value in values], f"{path}.{key}")
            for key in first
        }
    if first is None:
        if any(value is not None for value in values):
            raise ValueError(f"metric nullability mismatch at {path}")
        return None
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
            raise ValueError(f"metric type mismatch at {path}")
        return aggregate_leaf([float(value) for value in values])
    if any(value != first for value in values):
        raise ValueError(f"metric value mismatch at {path}")
    return first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    reports = []
    for seed in SEEDS:
        path = args.root / f"seed_{seed}" / f"{args.dataset}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing completed report: {path}")
        report = json.loads(path.read_text())
        if report.get("status") != "STAGE4_ANSWER_MODE_FORMAL_COMPLETED":
            raise ValueError(f"report is not complete: {path}")
        policy = report.get("policy_audit", {})
        if policy.get("optimizer_steps") != 0 or policy.get("parameter_updates") != 0:
            raise ValueError(f"formal report records updates: {path}")
        reports.append((seed, path, report))

    reference = reports[0][2]
    for seed, path, report in reports[1:]:
        for key in ("dataset", "split", "sample_count", "protocol_sha256"):
            if report.get(key) != reference.get(key):
                raise ValueError(f"{key} mismatch for seed {seed}: {path}")
    aggregate = {
        "format_version": 1,
        "scope": "Stage-4 v8 answer-mode formal three-seed aggregate; no best-seed selection",
        "dataset": reference["dataset"],
        "split": reference["split"],
        "sample_count": reference["sample_count"],
        "protocol_sha256": reference["protocol_sha256"],
        "seeds": [
            {"seed": seed, "report_sha256": sha256_file(path)}
            for seed, path, _ in reports
        ],
        "metrics": aggregate_tree([report["metrics"] for _, _, report in reports]),
        "passed": True,
    }
    atomic_write_json(args.output, aggregate)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
