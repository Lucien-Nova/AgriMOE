#!/usr/bin/env python3
"""Freeze every Stage-4 input SHA before resumable cache construction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data.formal import file_sha256

TASK_IDS = {
    "visual_description": 0,
    "plant_identification": 1,
    "health_assessment": 2,
    "disease_identification": 3,
    "visual_symptom_analysis": 4,
    "diagnostic_reasoning": 5,
    "land_cover_description": 6,
    "land_cover_presence": 7,
    "spatial_relation": 8,
    "geographic_context": 9,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--leakage-audit", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def directory_fingerprint(path: Path) -> dict[str, object]:
    files = sorted(item for item in path.rglob("*") if item.is_file())
    return {
        "path": str(path.resolve()),
        "files": {str(item.relative_to(path)): file_sha256(item) for item in files},
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Stage-4 training input lock already exists")
    leakage = json.loads(args.leakage_audit.read_text())
    if not leakage["passed"]:
        raise ValueError("cannot freeze Stage-4 inputs from a failing leakage audit")
    manifests = []
    observed_task_ids = set()
    train_count = 0
    development_count = 0
    for path in sorted(args.manifest_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        if "records" not in payload:
            continue
        task_ids = sorted({TASK_IDS[record["task"]] for record in payload["records"]})
        observed_task_ids.update(task_ids)
        count = payload["record_count"]
        if payload["partition"] == "train":
            train_count += count
        else:
            development_count += count
        manifests.append(
            {
                "dataset": payload["dataset"],
                "partition": payload["partition"],
                "path": str(path),
                "sha256": file_sha256(path),
                "record_count": count,
                "task_ids": task_ids,
            }
        )
    spectral_path = args.manifest_dir / "spectral_rehearsal.json"
    spectral = json.loads(spectral_path.read_text())
    if not spectral["passed"]:
        raise ValueError("spectral rehearsal manifest did not pass")
    for partition in ("train", "development"):
        for records in spectral[partition].values():
            observed_task_ids.update(record["task_id"] for record in records)
    report = {
        "format_version": 1,
        "scope": "Frozen Stage-4 inputs before cache build; no model outputs",
        "protocol": {"path": str(args.protocol), "sha256": file_sha256(args.protocol)},
        "leakage_audit": {
            "path": str(args.leakage_audit),
            "sha256": file_sha256(args.leakage_audit),
        },
        "manifests": manifests,
        "spectral_rehearsal": {
            "path": str(spectral_path),
            "sha256": file_sha256(spectral_path),
            "counts": spectral["counts"],
        },
        "initialization": {
            "stage1": {
                "path": str(args.stage1_checkpoint),
                "sha256": file_sha256(args.stage1_checkpoint),
            },
            "stage2": {
                "path": str(args.stage2_checkpoint),
                "sha256": file_sha256(args.stage2_checkpoint),
            },
            "stage3": {
                "path": str(args.stage3_checkpoint),
                "sha256": file_sha256(args.stage3_checkpoint),
            },
            "qwen": directory_fingerprint(args.qwen_model),
        },
        "record_counts": {
            "rgb_remote_train": train_count,
            "rgb_remote_development": development_count,
            "spectral_train_groups": sum(len(value) for value in spectral["train"].values()),
            "spectral_development_groups": sum(
                len(value) for value in spectral["development"].values()
            ),
        },
        "observed_task_ids": sorted(observed_task_ids),
        "checks": {
            "four_dataset_manifests_present": len(manifests) == 8,
            "all_thirteen_tasks_present": observed_task_ids == set(range(13)),
            "leakage_audit_passed": leakage["passed"],
            "spectral_rehearsal_passed": spectral["passed"],
        },
        "status": {
            "ready_for_resumable_cache_build": True,
            "ready_for_three_seed_training": False,
            "next_requirement": "build and audit resumable Stage-4 cache shards",
        },
    }
    report["passed"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        "checks": report["checks"],
        "status": report["status"],
        "passed": report["passed"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
