#!/usr/bin/env python3
"""Aggregate the three preregistered UFT U0/U1 seed reports."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


REGISTERED_SEEDS = (20260891, 20260892, 20260893)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phase_key(epoch: dict[str, Any]) -> str:
    return f"{epoch['phase']}_epoch_{int(epoch['global_epoch']):02d}"


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite aggregate report: {args.output}")

    reports = []
    for seed in REGISTERED_SEEDS:
        summary_path = args.input_dir / f"seed_{seed}" / "summary.json"
        report = json.loads(summary_path.read_text())
        if int(report["seed"]) != seed:
            raise ValueError(f"seed mismatch in {summary_path}")
        if len(report["epochs"]) != 3:
            raise ValueError(f"incomplete U0/U1 epochs for Seed {seed}")
        reports.append(report)

    phase_names = [phase_key(epoch) for epoch in reports[0]["epochs"]]
    phase_statistics = {}
    for phase_name in phase_names:
        values = [
            float(next(epoch for epoch in report["epochs"] if phase_key(epoch) == phase_name)["mean_loss"])
            for report in reports
        ]
        phase_statistics[phase_name] = {
            "mean_loss": statistics.fmean(values),
            "sample_std_loss": statistics.stdev(values),
            "minimum_loss": min(values),
            "maximum_loss": max(values),
        }

    seeds = []
    for report in reports:
        epochs = report["epochs"]
        for epoch in epochs:
            checkpoint_path = Path(epoch["checkpoint"]["path"])
            if sha256_file(checkpoint_path) != epoch["checkpoint"]["sha256"]:
                raise ValueError(f"checkpoint SHA mismatch: {checkpoint_path}")
        seeds.append(
            {
                "seed": report["seed"],
                "engineering_passed": report["engineering_passed"],
                "test_forward_count": report["test_forward_count"],
                "epochs": epochs,
                "final_checkpoint": epochs[-1]["checkpoint"],
            }
        )

    aggregate = {
        "format_version": 1,
        "stage": "UFT U0/U1 aggregate",
        "registered_seeds": list(REGISTERED_SEEDS),
        "seed_count": len(seeds),
        "phase_statistics": phase_statistics,
        "seeds": seeds,
        "engineering_passed": all(seed["engineering_passed"] for seed in seeds),
        "all_losses_finite": all(
            epoch["finite"] for seed in seeds for epoch in seed["epochs"]
        ),
        "total_test_forward_count": sum(seed["test_forward_count"] for seed in seeds),
        "ready_for_u2": all(seed["engineering_passed"] for seed in seeds)
        and all(epoch["finite"] for seed in seeds for epoch in seed["epochs"])
        and sum(seed["test_forward_count"] for seed in seeds) == 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
