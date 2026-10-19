#!/usr/bin/env python3
"""Rebuild formal manifests by excluding frozen perceptual-overlap image identities."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file

EXPECTED_STATUS = "W24_PERCEPTUAL_OVERLAP_EXCLUSION_REBUILD_PREREGISTERED"
EXPECTED_REVIEW_STATUS = "W24_PERCEPTUAL_OVERLAP_LABEL_BLIND_REVIEW_FAILED"
FLAGGED_DECISIONS = {"same_or_derived", "uncertain"}
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    return parser.parse_args()


def resolve_workspace_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def verify_artifact(specification: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = resolve_workspace_path(str(specification["path"]))
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha256_file(path) != str(specification["sha256"]):
        raise ValueError(f"frozen artifact SHA-256 mismatch: {path}")
    return path, load_json(path)


def load_protocol(
    protocol_path: Path, protocol_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    if sha256_file(protocol_path) != protocol_sha256:
        raise ValueError("overlap-exclusion protocol SHA-256 mismatch")
    protocol = load_json(protocol_path)
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("unexpected overlap-exclusion protocol status")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("selection_basis") != "frozen formal image SHA-256 only"
        or boundary.get("questions_or_answers_used") is not False
        or int(boundary.get("model_forwards", -1)) != 0
        or int(boundary.get("test_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
    ):
        raise ValueError("overlap-exclusion protocol violates the frozen data boundary")

    inputs = protocol["inputs"]
    _, review = verify_artifact(inputs["perceptual_review_result"])
    if review.get("status") != EXPECTED_REVIEW_STATUS:
        raise ValueError("perceptual review is not the frozen failed review")
    verify_artifact(inputs["decisions"])
    verify_artifact(inputs["perceptual_audit_result"])
    if (
        review.get("decisions", {}).get("sha256")
        != inputs["decisions"]["sha256"]
        or review.get("audit", {})
        .get("artifacts", {})
        .get("perceptual_audit_result", {})
        .get("sha256")
        != inputs["perceptual_audit_result"]["sha256"]
    ):
        raise ValueError("perceptual-review source lineage does not match the protocol")
    return protocol, review


def flagged_formal_hashes(
    review: dict[str, Any], protocol: dict[str, Any]
) -> tuple[set[str], dict[str, set[str]]]:
    rows = list(review.get("flagged_pairs", []))
    expected_ids = list(review.get("summary", {}).get("flagged_pair_ids", []))
    if [str(row.get("pair_id")) for row in rows] != expected_ids:
        raise ValueError("review flagged-pair order does not match its frozen summary")
    hashes: set[str] = set()
    by_dataset: dict[str, set[str]] = {}
    for row in rows:
        if str(row.get("decision")) not in FLAGGED_DECISIONS:
            raise ValueError("review contains a non-flagged decision in flagged_pairs")
        formal = row.get("candidate", {}).get("formal", {})
        digest = str(formal.get("sha256", ""))
        if len(digest) != 64 or digest != str(formal.get("image_id", "")):
            raise ValueError("flagged formal image lacks a stable SHA-256 identity")
        dataset = str(formal.get("dataset", ""))
        if not dataset:
            raise ValueError("flagged formal image lacks a dataset identity")
        hashes.add(digest)
        by_dataset.setdefault(dataset, set()).add(digest)

    exclusion = protocol["exclusion"]
    if len(hashes) != int(exclusion["expected_flagged_formal_image_count"]):
        raise ValueError("unexpected unique flagged formal-image count")
    expected_by_dataset = {
        str(dataset): int(count)
        for dataset, count in exclusion["expected_unique_images_by_dataset"].items()
    }
    observed_by_dataset = {
        dataset: len(values) for dataset, values in sorted(by_dataset.items())
    }
    if observed_by_dataset != expected_by_dataset:
        raise ValueError("unexpected flagged formal-image dataset distribution")
    return hashes, by_dataset


def rebuild_manifest(
    parent: dict[str, Any],
    flagged_hashes: set[str],
    specification: dict[str, Any],
    *,
    protocol_sha256: str,
    review_sha256: str,
    decisions_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    records = list(parent.get("records", []))
    if (
        str(parent.get("dataset")) != str(specification["dataset"])
        or str(parent.get("split")) != str(specification["split"])
        or len(records) != int(specification["expected_before"])
        or int(parent.get("retained_question_count", -1)) != len(records)
    ):
        raise ValueError("parent manifest identity or count mismatch")

    retained: list[dict[str, Any]] = []
    matched: set[str] = set()
    for record in records:
        images = record.get("images")
        if not isinstance(images, list) or not images:
            raise ValueError("retained formal record has no frozen image identities")
        record_matches = {
            str(image.get("sha256"))
            for image in images
            if str(image.get("sha256")) in flagged_hashes
        }
        if record_matches:
            matched.update(record_matches)
        else:
            retained.append(record)

    excluded_count = len(records) - len(retained)
    if (
        excluded_count != int(specification["expected_excluded"])
        or len(retained) != int(specification["expected_after"])
        or len(matched) != int(specification["expected_matched_flagged_images"])
    ):
        raise ValueError("overlap-excluded manifest count mismatch")

    rebuilt = deepcopy(parent)
    rebuilt["scope"] = (
        "W24 perceptual-overlap-excluded formal candidate; "
        "image-identity-only filter with no model outputs"
    )
    rebuilt["retained_question_count"] = len(retained)
    excluded_counts = dict(rebuilt.get("excluded_question_counts", {}))
    excluded_counts["perceptual_overlap_flagged_image"] = excluded_count
    rebuilt["excluded_question_counts"] = excluded_counts
    rebuilt["records"] = retained
    rebuilt["overlap_exclusion"] = {
        "protocol_sha256": protocol_sha256,
        "perceptual_review_result_sha256": review_sha256,
        "decisions_sha256": decisions_sha256,
        "match_key": "record.images[*].sha256",
        "record_rule": "exclude the complete record if any image SHA-256 is flagged",
        "flagged_decisions": sorted(FLAGGED_DECISIONS),
        "parent_manifest": {
            "path": str(specification["path"]),
            "sha256": str(specification["sha256"]),
        },
        "input_retained_question_count": len(records),
        "newly_excluded_question_count": excluded_count,
        "output_retained_question_count": len(retained),
        "matched_flagged_image_count": len(matched),
    }
    accounted = len(retained) + sum(int(value) for value in excluded_counts.values())
    if accounted != int(rebuilt.get("source_question_count", -1)):
        raise ValueError("rebuilt manifest does not account for every source question")
    report = {
        "dataset": str(parent["dataset"]),
        "split": str(parent["split"]),
        "before": len(records),
        "excluded_records": excluded_count,
        "after": len(retained),
        "matched_flagged_images": len(matched),
    }
    return rebuilt, report, matched


def execute(protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    protocol, review = load_protocol(protocol_path, protocol_sha256)
    flagged_hashes, by_dataset = flagged_formal_hashes(review, protocol)
    inputs = protocol["inputs"]
    review_sha = str(inputs["perceptual_review_result"]["sha256"])
    decisions_sha = str(inputs["decisions"]["sha256"])

    prepared: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    reports: list[dict[str, Any]] = []
    all_matched: set[str] = set()
    parent_audit: dict[str, dict[str, str]] = {}
    for name, specification in inputs["parent_manifests"].items():
        path, parent = verify_artifact(specification)
        rebuilt, report, matched = rebuild_manifest(
            parent,
            flagged_hashes,
            specification,
            protocol_sha256=protocol_sha256,
            review_sha256=review_sha,
            decisions_sha256=decisions_sha,
        )
        prepared.append((str(specification["output_name"]), rebuilt, report))
        reports.append(report)
        all_matched.update(matched)
        parent_audit[str(name)] = {"path": str(path), "sha256": sha256_file(path)}
    if all_matched != flagged_hashes:
        raise ValueError("not every flagged formal image is covered by target manifests")

    expected_total_excluded = int(protocol["exclusion"]["expected_excluded_record_count"])
    if sum(int(row["excluded_records"]) for row in reports) != expected_total_excluded:
        raise ValueError("unexpected total overlap-excluded record count")

    output_dir = resolve_workspace_path(protocol["execution"]["output_dir"])
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite overlap-excluded output: {output_dir}")
    output_dir.mkdir(parents=True)
    outputs: dict[str, dict[str, str]] = {}
    for output_name, rebuilt, report in prepared:
        output_path = output_dir / output_name
        atomic_write_json(output_path, rebuilt)
        report["output"] = str(output_path)
        report["sha256"] = sha256_file(output_path)
        outputs[output_name] = {"path": str(output_path), "sha256": report["sha256"]}

    result = {
        "format_version": 1,
        "scope": "W24 image-identity-only perceptual-overlap formal-manifest rebuild",
        "status": "W24_PERCEPTUAL_OVERLAP_EXCLUSION_REBUILD_PASSED",
        "artifact_audit": {
            "protocol": {"path": str(protocol_path), "sha256": protocol_sha256},
            "perceptual_review_result": inputs["perceptual_review_result"],
            "decisions": inputs["decisions"],
            "parent_manifests": parent_audit,
        },
        "summary": {
            "unique_flagged_formal_images": len(flagged_hashes),
            "unique_flagged_images_by_dataset": {
                dataset: len(values) for dataset, values in sorted(by_dataset.items())
            },
            "newly_excluded_records": expected_total_excluded,
            "manifests": reports,
        },
        "outputs": outputs,
        "checks": {
            "all_flagged_formal_images_matched": all_matched == flagged_hashes,
            "only_flagged_image_identity_rule_used": True,
            "parent_record_order_preserved": True,
            "expected_counts_exact": True,
            "original_manifests_modified": False,
        },
        "policy_audit": {
            "questions_or_answers_used": False,
            "model_forwards": 0,
            "test_forwards": 0,
            "parameter_updates": 0,
            "automatic_training_sample_removal": False,
            "formal_evaluation_authorized": False,
            "zero_shot_claim_authorized_by_this_rebuild_alone": False,
        },
    }
    atomic_write_json(output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))
    return result


def main() -> None:
    args = parse_args()
    execute(args.protocol, args.protocol_sha256)


if __name__ == "__main__":
    main()
