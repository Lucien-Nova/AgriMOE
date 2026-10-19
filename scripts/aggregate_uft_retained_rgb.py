#!/usr/bin/env python3
"""Aggregate three frozen-Seed retained RGB evaluation reports."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def stats(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.fmean(values), "sample_std": statistics.stdev(values)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads((args.input_dir / f"seed_{seed}.json").read_text()) for seed in (20260891, 20260892, 20260893)]
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    metric_names = tuple(reports[0]["metrics"])
    task_ids = sorted(reports[0]["per_task"], key=int)
    report = {
        "format_version": 1,
        "scope": "UFT retained RGB three-Seed aggregate",
        "dataset": reports[0]["dataset"],
        "split": reports[0]["split"],
        "sample_count_per_seed": reports[0]["sample_count"],
        "seeds": [record["seed"] for record in reports],
        "mean_loss": stats([float(record["mean_loss"]) for record in reports]),
        "metrics": {name: stats([float(record["metrics"][name]) for record in reports]) for name in metric_names},
        "per_task": {
            task_id: {
                "count": reports[0]["per_task"][task_id]["count"],
                **{name: stats([float(record["per_task"][task_id][name]) for record in reports]) for name in metric_names},
            }
            for task_id in task_ids
        },
        "total_test_forward_count": sum(record["test_forward_count"] for record in reports),
        "complete": all(record["sample_count"] == reports[0]["sample_count"] for record in reports),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
