#!/usr/bin/env python3
"""Audit retained answer modes before any corrected formal model forward.

The retained manifest intentionally stores identities and hashes only.  This audit
resolves each record through its immutable source annotation and verifies that the
prompt/scorer contract is defined for the source answer mode.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agrimoe.data.formal import RetainedEvaluationDataset, file_sha256
from agrimoe.evaluation.formal_vlm import build_formal_prompt, parse_prediction


def _workspace_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() and path.exists():
        return path
    if path.exists():
        return path
    # Audit files use repository-relative paths; also accept paths prefixed with
    # the repository directory name when invoked from its parent.
    if path.parts and path.parts[0] == "AgriMoE":
        candidate = Path(*path.parts[1:])
        if candidate.exists():
            return candidate
    return path


def _manifest_entries(audit: dict[str, Any], manifest_dir: Path) -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "manifest" in value and "manifest_sha256" in value:
                entries.append(
                    (
                        _workspace_path(str(value["manifest"])),
                        str(value["manifest_sha256"]),
                    )
                )
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(audit)
    # Include derived retained manifests (for example the decodable AgMMU and
    # visual-only AgroMind subsets) even when they were created after the
    # original loader audit.
    for path in manifest_dir.glob("*_retained.json"):
        entries.append((path, file_sha256(path)))
    unique: dict[str, tuple[Path, str]] = {}
    for path, digest in entries:
        unique[path.name] = (path, digest)
    return [unique[name] for name in sorted(unique)]


def audit_manifest(path: Path, expected_sha256: str) -> dict[str, Any]:
    dataset = RetainedEvaluationDataset(
        path,
        expected_manifest_sha256=expected_sha256,
        verify_image_hashes=False,
    )
    mode_counts = Counter(sample.answer_mode for sample in dataset.samples)
    option_counts = Counter(bool(sample.options) for sample in dataset.samples)
    letter_counts = Counter(bool(sample.valid_letters) for sample in dataset.samples)
    prompt_failures: list[str] = []
    reference_parse_failures: list[str] = []
    for sample in dataset.samples:
        try:
            build_formal_prompt(
                sample.question,
                answer_mode=sample.answer_mode,
                options=sample.options,
                valid_letters=sample.valid_letters,
            )
        except (TypeError, ValueError) as error:
            prompt_failures.append(f"{sample.question_id}: {error}")
        try:
            parsed = parse_prediction(
                sample.answer,
                answer_mode=sample.answer_mode,
                valid_letters=sample.valid_letters,
                options=sample.options,
            )
            if not parsed:
                reference_parse_failures.append(sample.question_id)
        except (TypeError, ValueError) as error:
            reference_parse_failures.append(f"{sample.question_id}: {error}")
    return {
        "manifest": str(path.resolve()),
        "manifest_sha256": expected_sha256,
        "dataset": dataset.samples[0].dataset,
        "split": dataset.samples[0].split,
        "sample_count": len(dataset),
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "options_present_counts": dict(
            sorted(option_counts.items(), key=lambda item: str(item[0]))
        ),
        "valid_letters_present_counts": dict(
            sorted(letter_counts.items(), key=lambda item: str(item[0]))
        ),
        "task_category_counts": dict(
            sorted(Counter(s.task_category for s in dataset.samples).items())
        ),
        "prompt_contract_failures": prompt_failures,
        "reference_parse_failures": reference_parse_failures,
        "prompt_contract_passed": not prompt_failures,
        "reference_parse_passed": not reference_parse_failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-audit",
        type=Path,
        default=Path("outputs/formal_suite_v1/retained/retained_manifest_audit.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = json.loads(args.manifest_audit.read_text())
    manifests = _manifest_entries(audit, args.manifest_audit.parent)
    if not manifests:
        raise ValueError("retained manifest audit contains no manifest entries")
    datasets = [audit_manifest(path, digest) for path, digest in manifests]
    report = {
        "format_version": 1,
        "scope": "retained formal answer-mode and scorer contract audit",
        "status": "ANSWER_MODE_AUDIT_PASSED"
        if all(
            item["prompt_contract_passed"] and item["reference_parse_passed"]
            for item in datasets
        )
        else "ANSWER_MODE_AUDIT_FAILED",
        "zero_shot_definition": (
            "zero-shot means no dataset-specific parameter update after the frozen "
            "unified-training checkpoint; it does not mean an untrained base model"
        ),
        "training_boundary": {
            "unified_training_datasets": [
                "CDDM",
                "PlantExpertVQA",
                "AgroInstruct",
                "Agriculture-Vision",
                "BigEarthNet-S2",
                "SICKLE",
                "WHU-Hi",
            ],
            "in_domain_retained_after_unified_training": ["CDDM", "PlantExpertVQA"],
            "transfer_zero_shot_after_unified_training": [
                "EarthVQA",
                "AgMMU",
                "AgroMind",
            ],
            "dataset_specific_finetuning_on_retained": "forbidden",
        },
        "manifests": datasets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(args.output)
    print(json.dumps({key: value for key, value in report.items() if key != "manifests"}, indent=2))


if __name__ == "__main__":
    main()
