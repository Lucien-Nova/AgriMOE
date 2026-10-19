#!/usr/bin/env python3
"""Freeze remediated dataset roles after Phase-0 retained manifests pass."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-audit", type=Path, required=True)
    parser.add_argument("--retained-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("final Phase-0 role table already exists")
    initial = json.loads(args.initial_audit.read_text())
    retained = json.loads(args.retained_audit.read_text())
    if not retained.get("passed", False):
        raise ValueError("cannot freeze dataset roles from a failing retained audit")
    formal_candidates = []
    for split in retained["splits"]:
        formal_candidates.append(
            {
                "dataset": split["dataset"],
                "split": split["split"],
                "evidence_level": split["evidence_level"],
                "source_questions": split["source_questions"],
                "retained_questions": split["retained_questions"],
                "excluded_question_counts": split["excluded_question_counts"],
                "manifest": split["manifest"],
                "manifest_sha256": split["manifest_sha256"],
                "status": "ready_for_loader_development",
            }
        )
    report = {
        "format_version": 1,
        "scope": "Phase-0 roles after missing/blank/train-overlap remediation",
        "source_audits": {
            "initial": {
                "path": str(args.initial_audit),
                "sha256": file_sha256(args.initial_audit),
                "ready": initial["ready_for_formal_evaluation"],
            },
            "retained": {
                "path": str(args.retained_audit),
                "sha256": file_sha256(args.retained_audit),
                "passed": retained["passed"],
            },
        },
        "formal_candidates": formal_candidates,
        "fixed_roles": [
            {
                "dataset": "EarthVQA",
                "split": "test",
                "evidence_level": "D",
                "status": "unscorable_locally_empty_answers",
            },
            {
                "dataset": "WHU-Hi-HanChuan",
                "split": "formal_test",
                "evidence_level": "A",
                "status": "consumed_formal_8_of_8_passed_no_rerun",
            },
            {
                "dataset": "BigEarthNet-S2",
                "split": "acceptance_v2_768",
                "evidence_level": "C",
                "status": "consumed_development_requires_new_sealed_manifest",
            },
            {
                "dataset": "SICKLE",
                "split": "train_val_internal_test",
                "evidence_level": "C",
                "status": "consumed_development_and_internal_test",
            },
        ],
        "known_source_issues": {
            "AgMMU": {
                "source_records": 772,
                "exact_duplicate_records": 2,
                "unique_records": 770,
                "blank_answer_records": 1,
                "retained_records": 769,
            },
            "EarthVQA_test": "63,216 QA rows have blank local answers",
            "AgroMind": "missing image references removed per task; retained counts are fixed",
            "CDDM": "missing and train-overlapping diagnosis rows removed",
            "PlantExpertVQA": "blank-answer and train/development-overlapping rows removed",
        },
        "phase0_status": {
            "registry_complete": True,
            "retained_manifests_complete": True,
            "ready_for_loader_development": True,
            "ready_for_model_formal_evaluation": False,
            "next_requirement": (
                "implement and validate formal loaders/scorers on non-formal fixtures"
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["phase0_status"], indent=2))


if __name__ == "__main__":
    main()
