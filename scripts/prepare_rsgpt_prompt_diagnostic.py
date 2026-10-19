#!/usr/bin/env python3
"""Build a deterministic reference-free RSGPT prompt diagnostic job."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if file_sha256(args.config.resolve()) != args.config_sha256:
        raise ValueError("RSGPT diagnostic config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    if config.get("state") != "PREREGISTERED_CALIBRATION_ONLY":
        raise PermissionError("RSGPT diagnostic is not Calibration-only")
    parent_path = Path(config["parent_job"]["path"])
    if file_sha256(parent_path.resolve()) != config["parent_job"]["sha256"]:
        raise ValueError("RSGPT parent Calibration job drifted")
    parent = json.loads(parent_path.read_text())
    if parent.get("sealed_test_forward_count") != 0 or parent.get("split") != "calibration":
        raise PermissionError("RSGPT diagnostic parent is not sealed Calibration")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in parent["records"]:
        groups[(record["dataset"], record["answer_mode"])].append(record)
    rng = random.Random(int(config["seed"]))
    selected = []
    for specification in config["strata"]:
        key = (specification["dataset"], specification["answer_mode"])
        candidates = sorted(groups[key], key=lambda row: row["sample_id"])
        rng.shuffle(candidates)
        count = int(specification["records"])
        if len(candidates) < count:
            raise ValueError(f"RSGPT diagnostic stratum is undersized: {key}")
        selected.extend(candidates[:count])
    selected.sort(key=lambda row: row["sample_id"])
    output = {
        "schema_version": 1,
        "scope": config["scope"],
        "split": "calibration",
        "sealed_test_forward_count": 0,
        "parent_job_sha256": config["parent_job"]["sha256"],
        "selection_metrics_use_references": False,
        "record_count": len(selected),
        "records": selected,
    }
    output_path = Path(config["outputs"]["job"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "status": "PASS",
                "records": len(selected),
                "output": str(output_path),
                "sha256": file_sha256(output_path),
                "sealed_test_forward_count": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
