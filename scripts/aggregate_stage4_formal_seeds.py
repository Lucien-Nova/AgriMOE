#!/usr/bin/env python3
"""Aggregate three frozen Stage-4 seed summaries without selecting a best seed."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def summarize(values: list[float]) -> dict[str, float]:
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values)
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - 4.303 * standard_deviation / len(values) ** 0.5,
        "ci95_high": mean + 4.303 * standard_deviation / len(values) ** 0.5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("three-seed Stage-4 summary already exists")
    records = []
    for path in sorted(args.root.glob("seed_*/formal_seed_summary.json")):
        summary = json.loads(path.read_text())
        selected = summary["history"][summary["selected_epoch"] - 1]["val"]
        records.append(
            {
                "seed": summary["seed"],
                "selected_epoch": summary["selected_epoch"],
                "checkpoint": summary["selected_checkpoint"],
                "checkpoint_sha256": summary["selected_checkpoint_sha256"],
                "macro_dataset_task_token_f1": selected["macro_dataset_task_token_f1"],
                "macro_dataset_task_loss": selected["macro_dataset_task_loss"],
                "routing_entropy": selected["routing"]["normalized_entropy"],
                "nonempty_rate": selected["nonempty_rate"],
                "summary_sha256": sha256_file(path),
            }
        )
    if [record["seed"] for record in records] != [20260731, 20260801, 20260802]:
        raise ValueError("formal Stage-4 seed set is incomplete")
    metrics = {
        name: summarize([float(record[name]) for record in records])
        for name in (
            "macro_dataset_task_token_f1",
            "macro_dataset_task_loss",
            "routing_entropy",
        )
    }
    report = {
        "format_version": 1,
        "scope": "Stage-4 formal three-seed aggregate; no best-seed selection",
        "seeds": records,
        "metrics": metrics,
        "all_nonempty_gates_passed": all(record["nonempty_rate"] == 1.0 for record in records),
        "passed": True,
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
