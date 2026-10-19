#!/usr/bin/env python3
"""Audit Stage-4 manifests against development and retained formal evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agrimoe.data.formal import file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--formal-roles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def retained_formal_hashes(roles_path: Path) -> tuple[set[str], set[str]]:
    images = set()
    questions = set()
    roles = json.loads(roles_path.read_text())
    for candidate in roles["formal_candidates"]:
        manifest = json.loads(Path(candidate["manifest"]).read_text())
        for record in manifest["records"]:
            questions.add(record["question_sha256"])
            images.update(image["sha256"] for image in record["images"])
    return images, questions


def image_digest(record: dict[str, Any], cache: dict[Path, str]) -> str:
    if record["question_id"].startswith("AgroInstruct:"):
        return record["image_key"]
    path = Path(record["image_reference"])
    if path not in cache:
        if not path.is_file():
            raise FileNotFoundError(f"Stage-4 manifest image is missing: {path}")
        cache[path] = file_sha256(path)
    return cache[path]


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Stage-4 manifest audit already exists")
    formal_images, formal_questions = retained_formal_hashes(args.formal_roles)
    records = []
    image_cache = {}
    for manifest_path in sorted(args.manifest_dir.glob("*.json")):
        manifest = json.loads(manifest_path.read_text())
        if "records" not in manifest:
            continue
        for record in manifest["records"]:
            records.append(
                {
                    "dataset": manifest["dataset"],
                    "partition": manifest["partition"],
                    "question_id": record["question_id"],
                    "question_sha256": record["question_sha256"],
                    "answer_sha256": record["answer_sha256"],
                    "image_sha256": image_digest(record, image_cache),
                }
            )
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_image[record["image_sha256"]].append(record)
        by_question[record["question_sha256"]].append(record)

    cross_partition_images = []
    for digest, group in by_image.items():
        if {record["partition"] for record in group} == {"train", "development"}:
            cross_partition_images.append(
                {
                    "image_sha256": digest,
                    "datasets": sorted({record["dataset"] for record in group}),
                    "train_records": sum(record["partition"] == "train" for record in group),
                    "development_records": sum(
                        record["partition"] == "development" for record in group
                    ),
                }
            )
    cross_partition_questions = []
    for digest, group in by_question.items():
        if {record["partition"] for record in group} == {"train", "development"}:
            cross_partition_questions.append(
                {
                    "question_sha256": digest,
                    "datasets": sorted({record["dataset"] for record in group}),
                }
            )
    formal_image_records = [
        record for record in records if record["image_sha256"] in formal_images
    ]
    formal_question_records = [
        record
        for record in records
        if record["question_sha256"] in formal_questions
    ]
    question_ids = Counter((record["dataset"], record["question_id"]) for record in records)
    report = {
        "format_version": 1,
        "scope": "Stage-4 train/development/formal leakage audit; no model outputs",
        "registry_sha256": file_sha256(args.registry),
        "record_count": len(records),
        "partition_counts": dict(Counter(record["partition"] for record in records)),
        "unique_image_hashes": len(by_image),
        "cross_partition_image_count": len(cross_partition_images),
        "cross_partition_question_count": len(cross_partition_questions),
        "formal_image_overlap_record_count": len(formal_image_records),
        "formal_question_template_overlap_record_count": len(formal_question_records),
        "duplicate_dataset_question_id_count": sum(
            count - 1 for count in question_ids.values()
        ),
        "cross_partition_images": cross_partition_images,
        "cross_partition_questions": cross_partition_questions[:100],
        "formal_image_overlap_records": formal_image_records[:100],
        "formal_question_template_overlap_records": formal_question_records[:100],
        "checks": {
            "no_train_development_image_overlap": not cross_partition_images,
            "no_duplicate_dataset_question_ids": all(
                count == 1 for count in question_ids.values()
            ),
            "no_formal_image_overlap": not formal_image_records,
        },
    }
    report["passed"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        key: report[key]
        for key in report
        if key.endswith("count") or key in {"checks", "passed"}
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
