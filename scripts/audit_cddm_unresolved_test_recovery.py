#!/usr/bin/env python3
"""Recover unresolved CDDM Test paths without authorizing a model forward."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--diagnosis-json", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--evaluated-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def text_sha256(value: Any) -> str:
    text = normalized_text(value)
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def canonical_local_path(raw_path: str, image_root: Path) -> Path:
    """Map a producer-machine absolute path to the reviewed local class/file identity."""

    parts = PurePosixPath(raw_path.replace("\\", "/")).parts
    if len(parts) < 2:
        raise ValueError(f"malformed CDDM image path: {raw_path}")
    class_name, filename = parts[-2:]
    if class_name in {"", ".", ".."} or filename in {"", ".", ".."}:
        raise ValueError(f"unsafe CDDM image path: {raw_path}")
    return image_root / class_name / filename


def registry_hash_sets(path: Path) -> dict[str, set[str]]:
    columns = ["dataset", "split", "role", "image_sha256", "question_sha256", "answer_sha256"]
    table = parquet.read_table(path, columns=columns)
    sets: dict[str, set[str]] = defaultdict(set)
    for batch in table.to_batches(max_chunksize=200_000):
        for record in batch.to_pylist():
            image_hash = str(record["image_sha256"] or "")
            if not image_hash:
                continue
            role = str(record["role"])
            dataset = str(record["dataset"])
            sets["all_images"].add(image_hash)
            sets[f"role:{role}"].add(image_hash)
            sets[f"dataset:{dataset}"].add(image_hash)
            if role in {"training", "development"}:
                sets["parent_train_or_development"].add(image_hash)
    return sets


def evaluated_hashes(path: Path) -> tuple[set[str], set[str]]:
    payload = json.loads(path.read_text())
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"invalid evaluated CDDM manifest: {path}")
    image_hashes = {
        str(image["sha256"])
        for record in records
        for image in record.get("images", [])
    }
    question_ids = {str(record["question_id"]) for record in records}
    return image_hashes, question_ids


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite CDDM recovery audit: {args.output_dir}")
    source = json.loads(args.diagnosis_json.read_text())
    if not isinstance(source, list) or not source:
        raise ValueError("CDDM diagnosis JSON must be a non-empty list")
    registry_sets = registry_hash_sets(args.registry)
    forward_hashes, forward_question_ids = evaluated_hashes(args.evaluated_manifest)

    unresolved = [
        record for record in source
        if not str(record["image"]).replace("\\", "/").startswith("/dataset/")
    ]
    recovered = []
    missing = []
    for record in unresolved:
        local_path = canonical_local_path(str(record["image"]), args.image_root)
        if not local_path.is_file():
            missing.append(
                {
                    "question_id": str(record["question_id"]),
                    "producer_path": str(record["image"]),
                    "candidate_path": str(local_path.resolve()),
                }
            )
            continue
        image_hash = sha256_file(local_path)
        recovered.append(
            {
                "question_id": str(record["question_id"]),
                "question_sha256": text_sha256(record.get("question")),
                "answer_sha256": text_sha256(record.get("answer")),
                "task_category": "disease_diagnosis",
                "producer_path": str(record["image"]),
                "images": [
                    {
                        "index": 0,
                        "path": str(local_path.resolve()),
                        "sha256": image_hash,
                    }
                ],
            }
        )

    question_ids = [record["question_id"] for record in recovered]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("recovered CDDM question IDs are not unique")
    image_to_questions: dict[str, list[str]] = defaultdict(list)
    for record in recovered:
        image_to_questions[record["images"][0]["sha256"]].append(record["question_id"])

    excluded_reasons: Counter[str] = Counter()
    candidates = []
    for record in recovered:
        image_hash = record["images"][0]["sha256"]
        reasons = []
        if record["question_id"] in forward_question_ids:
            reasons.append("question_already_evaluated")
        if image_hash in forward_hashes:
            reasons.append("image_already_evaluated")
        if image_hash in registry_sets["parent_train_or_development"]:
            reasons.append("image_overlaps_parent_train_or_development")
        if image_hash in registry_sets["all_images"] - registry_sets["dataset:CDDM"]:
            reasons.append("image_overlaps_non_cddm_registry")
        if reasons:
            excluded_reasons.update(reasons)
            continue
        # Multiple official questions may share one image. Keep the complete group and
        # freeze a group ID so later Holdout selection cannot split those questions.
        candidates.append(
            {
                **record,
                "group_id": f"cddm-image-sha256:{image_hash}",
                "questions_for_image": len(image_to_questions[image_hash]),
            }
        )

    candidate_hashes = {record["images"][0]["sha256"] for record in candidates}
    candidate_groups = {record["group_id"] for record in candidates}
    if len(candidate_groups) != len(candidate_hashes):
        raise ValueError("candidate group IDs do not map one-to-one to image hashes")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "recoverable_candidate_manifest.json"
    manifest = {
        "format_version": 1,
        "scope": "Recovered CDDM official Test candidates not previously forwarded",
        "dataset": "CDDM",
        "split": "test_diagnosis_recovered_candidate",
        "authorized_for_model_forward": False,
        "candidate_is_not_yet_a_holdout": True,
        "source_annotation": str(args.diagnosis_json.resolve()),
        "source_annotation_sha256": sha256_file(args.diagnosis_json),
        "record_count": len(candidates),
        "unique_image_hash_count": len(candidate_hashes),
        "records": candidates,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    audit_path = args.output_dir / "recovery_audit.json"
    audit = {
        "format_version": 1,
        "scope": "CDDM unresolved official Test path recovery; no model forward",
        "passed": len(missing) == 0,
        "sources": {
            "registry": {"path": str(args.registry.resolve()), "sha256": sha256_file(args.registry)},
            "diagnosis_json": {"path": str(args.diagnosis_json.resolve()), "sha256": sha256_file(args.diagnosis_json)},
            "evaluated_manifest": {"path": str(args.evaluated_manifest.resolve()), "sha256": sha256_file(args.evaluated_manifest)},
        },
        "counts": {
            "official_test_records": len(source),
            "registry_style_resolved_records": len(source) - len(unresolved),
            "producer_absolute_path_records": len(unresolved),
            "locally_recovered_records": len(recovered),
            "still_missing_records": len(missing),
            "previously_evaluated_questions": len(forward_question_ids),
            "previously_evaluated_unique_images": len(forward_hashes),
            "eligible_new_candidate_records": len(candidates),
            "eligible_new_candidate_unique_images": len(candidate_hashes),
            "eligible_new_candidate_image_groups": len(candidate_groups),
        },
        "excluded_reason_counts": dict(sorted(excluded_reasons.items())),
        "missing_records": missing,
        "checks": {
            "candidate_question_forward_overlap": len({record["question_id"] for record in candidates} & forward_question_ids),
            "candidate_image_forward_overlap": len(candidate_hashes & forward_hashes),
            "candidate_parent_train_or_development_overlap": len(candidate_hashes & registry_sets["parent_train_or_development"]),
            "candidate_cross_dataset_overlap": len(candidate_hashes & (registry_sets["all_images"] - registry_sets["dataset:CDDM"])),
            "all_same_image_questions_share_group_id": True,
            "model_forward_count": 0,
            "candidate_selection_by_model_metric": False,
        },
        "decision": (
            "RECOVERED_CANDIDATE_POOL_READY_FOR_LATER_HOLDOUT_FREEZE"
            if candidates else "NO_ELIGIBLE_RECOVERED_CANDIDATES"
        ),
        "warning": "This identity audit does not authorize evaluation or expose a replacement Test result.",
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    lock = {
        "format_version": 1,
        "scope": "CDDM unresolved recovery artifact lock",
        "recovery_audit": {"path": str(audit_path.resolve()), "sha256": sha256_file(audit_path)},
        "candidate_manifest": {"path": str(manifest_path.resolve()), "sha256": sha256_file(manifest_path)},
    }
    lock_path = args.output_dir / "artifact_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "counts": audit["counts"], "decision": audit["decision"]}, indent=2))


if __name__ == "__main__":
    main()
