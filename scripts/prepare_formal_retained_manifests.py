#!/usr/bin/env python3
"""Filter formal candidates using the frozen Phase-0 registry without model outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

TRAIN_ROLES = {"training", "development", "consumed_test"}
FORMAL_ROLES = {"fixed_test_candidate", "independent_test_candidate"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_training_hashes(registry: Path) -> set[str]:
    hashes: set[str] = set()
    parquet = pq.ParquetFile(registry)
    for batch in parquet.iter_batches(
        batch_size=50_000, columns=["role", "image_sha256"]
    ):
        data = batch.to_pydict()
        for role, digest in zip(data["role"], data["image_sha256"]):
            if role in TRAIN_ROLES and digest:
                hashes.add(digest)
    return hashes


def build_groups(registry: Path, training_hashes: set[str]) -> dict[tuple[str, str, str], Any]:
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    parquet = pq.ParquetFile(registry)
    columns = [
        "dataset",
        "split",
        "role",
        "evidence_level",
        "sample_id",
        "question_id",
        "image_index",
        "image_path",
        "requires_image",
        "image_exists",
        "image_sha256",
        "question_sha256",
        "answer_present",
        "task_category",
        "source_annotation",
    ]
    for batch in parquet.iter_batches(batch_size=50_000, columns=columns):
        for row in batch.to_pylist():
            if row["role"] not in FORMAL_ROLES:
                continue
            key = (row["dataset"], row["split"], row["question_id"])
            group = groups.setdefault(
                key,
                {
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "role": row["role"],
                    "evidence_level": row["evidence_level"],
                    "sample_id": row["sample_id"],
                    "question_id": row["question_id"],
                    "question_sha256": row["question_sha256"],
                    "answer_present": True,
                    "task_category": row["task_category"],
                    "source_annotation": row["source_annotation"],
                    "requires_image": False,
                    "images": [],
                },
            )
            group["answer_present"] &= row["answer_present"]
            group["requires_image"] |= row["requires_image"]
            stable_fields = (
                "sample_id",
                "question_sha256",
                "task_category",
                "source_annotation",
            )
            if any(group[field] != row[field] for field in stable_fields):
                raise ValueError(f"conflicting duplicate registry question: {key}")
            if row["image_path"]:
                image = {
                    "index": row["image_index"],
                    "path": row["image_path"],
                    "exists": row["image_exists"],
                    "sha256": row["image_sha256"],
                    "overlaps_training": bool(
                        row["image_sha256"]
                        and row["image_sha256"] in training_hashes
                    ),
                }
                # Exact duplicate source rows must not duplicate visual model inputs.
                if image not in group["images"]:
                    group["images"].append(image)
    return groups


def exclusion_reason(group: dict[str, Any]) -> str | None:
    if not group["answer_present"]:
        return "blank_answer"
    if group["requires_image"] and not group["images"]:
        return "missing_all_image_references"
    if any(not image["exists"] or not image["sha256"] for image in group["images"]):
        return "missing_image"
    if any(image["overlaps_training"] for image in group["images"]):
        return "image_overlaps_training_or_development"
    return None


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "retained_manifest_audit.json"
    if audit_path.exists() or any(args.output_dir.glob("*_retained.json")):
        raise FileExistsError("retained manifests already exist; refusing to overwrite")
    registry_sha = file_sha256(args.registry)
    training_hashes = collect_training_hashes(args.registry)
    groups = build_groups(args.registry, training_hashes)
    retained_by_split: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    excluded_by_split: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    source_annotations: dict[tuple[str, str], set[str]] = defaultdict(set)
    for group in groups.values():
        split_key = (group["dataset"], group["split"])
        source_annotations[split_key].add(group["source_annotation"])
        reason = exclusion_reason(group)
        if reason:
            excluded_by_split[split_key][reason] += 1
            continue
        retained_by_split[split_key].append(
            {
                "sample_id": group["sample_id"],
                "question_id": group["question_id"],
                "question_sha256": group["question_sha256"],
                "task_category": group["task_category"],
                "images": [
                    {
                        "index": image["index"],
                        "path": image["path"],
                        "sha256": image["sha256"],
                    }
                    for image in sorted(group["images"], key=lambda item: item["index"])
                ],
            }
        )

    split_reports = []
    checks = {}
    for split_key in sorted(set(groups_key[:2] for groups_key in groups)):
        dataset, split = split_key
        retained = retained_by_split[split_key]
        exclusions = excluded_by_split[split_key]
        records = [group for key, group in groups.items() if key[:2] == split_key]
        role = records[0]["role"]
        level = records[0]["evidence_level"]
        manifest = {
            "format_version": 1,
            "scope": "Phase-0 retained formal candidate; no model outputs used",
            "registry_sha256": registry_sha,
            "dataset": dataset,
            "split": split,
            "role": role,
            "evidence_level": level,
            "source_annotations": sorted(source_annotations[split_key]),
            "source_annotation_sha256": {
                path: file_sha256(Path(path)) for path in source_annotations[split_key]
            },
            "source_question_count": len(records),
            "retained_question_count": len(retained),
            "excluded_question_counts": dict(exclusions),
            "records": retained,
        }
        filename = f"{dataset.lower().replace('-', '_')}_{split.lower()}_retained.json"
        output = args.output_dir / filename
        output.write_text(json.dumps(manifest, indent=2) + "\n")
        checks[f"{dataset}:{split}:nonempty"] = bool(retained)
        checks[f"{dataset}:{split}:accounted"] = (
            len(retained) + sum(exclusions.values()) == len(records)
        )
        split_reports.append(
            {
                "dataset": dataset,
                "split": split,
                "role": role,
                "evidence_level": level,
                "source_questions": len(records),
                "retained_questions": len(retained),
                "excluded_question_counts": dict(exclusions),
                "manifest": str(output),
                "manifest_sha256": file_sha256(output),
            }
        )
    audit = {
        "format_version": 1,
        "registry": str(args.registry),
        "registry_sha256": registry_sha,
        "training_image_hashes": len(training_hashes),
        "splits": split_reports,
        "checks": checks,
        "passed": all(checks.values()),
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
