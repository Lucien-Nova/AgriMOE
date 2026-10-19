#!/usr/bin/env python3
"""Aggregate and integrity-check the three formal UFT U2 Seed outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


SEEDS = (20260891, 20260892, 20260893)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite U2 aggregate: {args.output}")

    records = []
    for seed in SEEDS:
        path = args.input_dir / f"seed_{seed}" / "summary.json"
        summary = json.loads(path.read_text())
        checkpoint = Path(summary["checkpoint"]["path"])
        observed_sha = sha256_file(checkpoint)
        if observed_sha != summary["checkpoint"]["sha256"]:
            raise ValueError(f"checkpoint SHA mismatch for Seed {seed}")
        if summary["seed"] != seed or summary["optimizer_steps"] != 1500:
            raise ValueError(f"incomplete or mismatched U2 Seed {seed}")
        records.append(summary)

    losses = [float(record["mean_loss"]) for record in records]
    report = {
        "format_version": 1,
        "stage": "UFT online U2 aggregate",
        "seeds": records,
        "loss_statistics": {
            "mean": statistics.fmean(losses),
            "sample_std": statistics.stdev(losses),
            "minimum": min(losses),
            "maximum": max(losses),
        },
        "total_optimizer_steps": sum(record["optimizer_steps"] for record in records),
        "total_test_forward_count": sum(record["test_forward_count"] for record in records),
        "engineering_passed": all(record["engineering_passed"] for record in records),
        "all_losses_finite": all(record["finite"] for record in records),
        "authorized_for_final_evaluation": all(record["engineering_passed"] for record in records)
        and all(record["finite"] for record in records)
        and sum(record["test_forward_count"] for record in records) == 0,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
