#!/usr/bin/env python3
"""Remove audited train/development image collisions from Stage-4 development manifests."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agrimoe.data.formal import file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--failed-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def image_digest(record: dict[str, Any], cache: dict[Path, str]) -> str:
    if record["question_id"].startswith("AgroInstruct:"):
        return record["image_key"]
    path = Path(record["image_reference"])
    if path not in cache:
        cache[path] = file_sha256(path)
    return cache[path]


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("remediated Stage-4 manifest directory already exists")
    failed_audit = json.loads(args.failed_audit.read_text())
    collision_hashes = {
        item["image_sha256"] for item in failed_audit["cross_partition_images"]
    }
    if len(collision_hashes) != failed_audit["cross_partition_image_count"]:
        raise ValueError("failed audit does not contain every collision hash")
    args.output_dir.mkdir(parents=True)
    reports = []
    image_cache = {}
    for source_path in sorted(args.manifest_dir.glob("*.json")):
        if source_path.name == "stage4_manifest_summary.json":
            continue
        manifest = json.loads(source_path.read_text())
        source_count = manifest["record_count"]
        if manifest["partition"] == "development":
            records = [
                record
                for record in manifest["records"]
                if image_digest(record, image_cache) not in collision_hashes
            ]
        else:
            records = manifest["records"]
        excluded = source_count - len(records)
        manifest["scope"] = (
            "Stage-4 preregistered data after train/development image-overlap remediation"
        )
        manifest["parent_manifest"] = str(source_path)
        manifest["parent_manifest_sha256"] = file_sha256(source_path)
        manifest["remediation_audit"] = str(args.failed_audit)
        manifest["remediation_audit_sha256"] = file_sha256(args.failed_audit)
        manifest["excluded_train_development_image_overlap_records"] = excluded
        manifest["records"] = records
        manifest["record_count"] = len(records)
        manifest["task_counts"] = dict(Counter(record["task"] for record in records))
        output_path = args.output_dir / source_path.name
        output_path.write_text(json.dumps(manifest, indent=2) + "\n")
        reports.append(
            {
                "dataset": manifest["dataset"],
                "partition": manifest["partition"],
                "source_count": source_count,
                "retained_count": len(records),
                "excluded_count": excluded,
                "manifest": str(output_path),
                "manifest_sha256": file_sha256(output_path),
                "task_counts": manifest["task_counts"],
            }
        )
    summary = {
        "format_version": 1,
        "scope": "Stage-4 manifest overlap remediation; no model outputs",
        "failed_audit": str(args.failed_audit),
        "failed_audit_sha256": file_sha256(args.failed_audit),
        "collision_image_hash_count": len(collision_hashes),
        "manifests": reports,
        "excluded_record_count": sum(item["excluded_count"] for item in reports),
        "checks": {
            "training_manifests_unchanged": all(
                item["source_count"] == item["retained_count"]
                for item in reports
                if item["partition"] == "train"
            ),
            "all_task_buckets_remain_nonempty": all(
                all(count > 0 for count in item["task_counts"].values())
                for item in reports
            ),
        },
    }
    summary["passed"] = all(summary["checks"].values())
    summary_path = args.output_dir / "stage4_manifest_remediation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
