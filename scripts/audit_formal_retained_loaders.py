#!/usr/bin/env python3
"""Verify frozen retained manifests through the Phase-1 read-only loaders."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from agrimoe.data.formal import RetainedEvaluationDataset, file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def audit_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    manifest_path = Path(candidate["manifest"])
    dataset = RetainedEvaluationDataset(
        manifest_path,
        expected_manifest_sha256=candidate["manifest_sha256"],
        verify_image_hashes=True,
    )
    task_counts = Counter(sample.task_category for sample in dataset.samples)
    image_paths = [path for sample in dataset.samples for path in sample.image_paths]
    return {
        "dataset": candidate["dataset"],
        "split": candidate["split"],
        "evidence_level": candidate["evidence_level"],
        "manifest": str(manifest_path),
        "manifest_sha256": dataset.manifest_sha256,
        "registry_sha256": dataset.registry_sha256,
        "sample_count": len(dataset),
        "task_counts": dict(sorted(task_counts.items())),
        "image_reference_count": len(image_paths),
        "unique_image_path_count": len(set(image_paths)),
        "source_annotations_verified": True,
        "question_hashes_verified": True,
        "image_paths_and_order_verified": True,
        "image_hashes_verified": True,
        "passed": True,
    }


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError("formal loader audit already exists; refusing to overwrite")
    roles = json.loads(args.roles.read_text())
    if not roles["phase0_status"]["ready_for_loader_development"]:
        raise ValueError("Phase-0 role table does not permit loader development")
    reports = []
    for candidate in roles["formal_candidates"]:
        print(
            f"auditing {candidate['dataset']} split={candidate['split']}",
            flush=True,
        )
        reports.append(audit_candidate(candidate))
    registry_hashes = {report["registry_sha256"] for report in reports}
    report = {
        "format_version": 1,
        "scope": "Phase-1 retained loader integrity audit; no model forward or predictions",
        "roles": str(args.roles),
        "roles_sha256": file_sha256(args.roles),
        "candidate_count": len(reports),
        "candidates": reports,
        "checks": {
            "all_candidates_passed": all(item["passed"] for item in reports),
            "all_candidates_share_registry": len(registry_hashes) == 1,
            "candidate_counts_match_roles": all(
                report_item["sample_count"] == role_item["retained_questions"]
                for report_item, role_item in zip(reports, roles["formal_candidates"])
            ),
        },
    }
    report["passed"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": report["checks"], "passed": report["passed"]}, indent=2))


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.output.with_suffix(args.output.suffix + ".lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
    except FileExistsError as error:
        raise RuntimeError(f"another formal loader audit holds {lock_path}") from error
    try:
        run(args)
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
