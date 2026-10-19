#!/usr/bin/env python3
"""Aggregate the three frozen AgriMoE Retained Test seed reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file  # noqa: I001

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/formal_comparisons/stage3/agrimoe_track_b_formal_test_v1.json"
SEEDS = (20260911, 20260912, 20260913)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--protocol-sha256", required=True)
    return parser.parse_args()


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _aggregate(
    nodes: list[Any], *, key: str = "", require_identical_counts: bool = True
) -> Any:
    if not nodes:
        raise ValueError("cannot aggregate an empty node list")
    if all(isinstance(node, (int, float)) and not isinstance(node, bool) for node in nodes):
        if require_identical_counts and key in {
            "sample_count",
            "count",
            "formal_test_forwards",
            "optimizer_steps",
            "parameter_updates",
        }:
            if len(set(nodes)) != 1:
                raise ValueError(f"non-identical frozen count for {key}: {nodes}")
            return nodes[0]
        values = [float(node) for node in nodes]
        return {"mean": sum(values) / len(values), "std": _std(values)}
    if all(isinstance(node, list) for node in nodes):
        lengths = {len(node) for node in nodes}
        if len(lengths) != 1:
            raise ValueError(f"list lengths differ for {key}")
        if all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for node in nodes
            for value in node
        ):
            columns = [[float(node[index]) for node in nodes] for index in range(len(nodes[0]))]
            return {
                "mean": [sum(column) / len(column) for column in columns],
                "std": [_std(column) for column in columns],
            }
        return [
            _aggregate(
                [node[index] for node in nodes],
                key=key,
                require_identical_counts=require_identical_counts,
            )
            for index in range(len(nodes[0]))
        ]
    if all(isinstance(node, dict) for node in nodes):
        keys = set(nodes[0])
        if any(set(node) != keys for node in nodes[1:]):
            raise ValueError(f"dictionary keys differ for {key}")
        return {
            child: _aggregate(
                [node[child] for node in nodes],
                key=child,
                require_identical_counts=require_identical_counts,
            )
            for child in sorted(keys)
        }
    if len({json.dumps(node, sort_keys=True, ensure_ascii=False) for node in nodes}) != 1:
        raise ValueError(f"non-identical non-numeric value for {key}")
    return nodes[0]


def main() -> None:
    args = parse_args()
    protocol_sha = sha256_file(args.protocol)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("formal AgriMoE Test protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "AGRIMOE_TRACK_B_FORMAL_RETAINED_PREREGISTERED":
        raise PermissionError("protocol does not authorize AgriMoE Retained Test")
    output_root = _resolve(protocol["execution"]["output_root"])
    output_path = output_root / "aggregate_report.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite aggregate report: {output_path}")

    reports = []
    for seed in SEEDS:
        report_path = output_root / f"seed_{seed}" / "formal_test_summary.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"missing completed seed report: {report_path}")
        report = json.loads(report_path.read_text())
        expected = {
            "status": "AGRIMOE_TRACK_B_FORMAL_RETAINED_COMPLETED",
            "seed": seed,
            "protocol_sha256": protocol_sha,
            "checkpoint_sha256": protocol["checkpoints"][str(seed)]["sha256"],
            "sample_count": protocol["data"]["total_records"],
        }
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"seed {seed} report failed identity check for {key}")
        reports.append(report)

    aggregate = {
        "format_version": 1,
        "scope": "AgriMoE Track B three-seed frozen Retained Test aggregate",
        "status": "AGRIMOE_TRACK_B_FORMAL_RETAINED_AGGREGATED",
        "protocol_sha256": protocol_sha,
        "seeds": list(SEEDS),
        "sample_count": protocol["data"]["total_records"],
        "checkpoints": protocol["checkpoints"],
        "seed_reports": [
            {
                "seed": report["seed"],
                "path": str(
                    (output_root / f"seed_{report['seed']}" / "formal_test_summary.json").resolve()
                ),
                "sha256": sha256_file(
                    output_root / f"seed_{report['seed']}" / "formal_test_summary.json"
                ),
                "predictions_jsonl": report["predictions_jsonl"],
            }
            for report in reports
        ],
        "metrics": _aggregate([report["metrics"] for report in reports]),
        # The routing sample count covers the last greedy generation step per batch. It can
        # differ across seeds when generated sequences stop at different steps, unlike the
        # frozen Retained Test sample counts checked above and within the task metrics.
        "routing": _aggregate(
            [report["routing"] for report in reports],
            require_identical_counts=False,
        ),
        "policy_audit": _aggregate([report["policy_audit"] for report in reports]),
        "aggregation_rule": (
            "mean and sample standard deviation across the three frozen seeds; "
            "no Test-based selection"
        ),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
