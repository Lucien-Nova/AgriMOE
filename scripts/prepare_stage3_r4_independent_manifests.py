#!/usr/bin/env python3
"""Freeze deterministic independent Train/Calibration/Holdout manifests for R4."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from audit_stage3_r4_independent_pool import (
    build_unique_mapping,
    cache_image_hashes,
    load_manifest_hashes,
    stable_set_digest,
)

from agrimoe.data.stage4_cache import sha256_file

NAMESPACE = "stage3-r4-independent-v1"
TASK_ORDER = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
TASK_TARGETS = {
    "Independent-Train": 4_000,
    "Independent-Calibration": 1_000,
    "Independent-Holdout": 1_000,
}
SOURCE_TASK_MAP = {
    "": "visual_description",
    "Comprehensive Description": "visual_description",
    "Plant Species Identification": "plant_identification",
    "Existence & Sanity Check": "health_assessment",
    "General Health Assessment": "health_assessment",
    "Specific Disease Identification": "disease_identification",
    "Detailed Verification": "visual_symptom_analysis",
    "Visual Attribute Grounding": "visual_symptom_analysis",
    "Causal Reasoning": "diagnostic_reasoning",
    "Counterfactual Reasoning": "diagnostic_reasoning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity-audit", type=Path, required=True)
    parser.add_argument("--capacity-audit-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def checked_sha256(path: Path, expected: str, label: str) -> str:
    """Reject input drift before any manifest records are selected."""

    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def partition_for_hash(image_hash: str) -> str:
    """Assign all aliases of one image content hash to the same fixed partition."""

    digest = hashlib.sha256(f"{NAMESPACE}|{image_hash}".encode()).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket < 70:
        return "Independent-Train"
    if bucket < 85:
        return "Independent-Calibration"
    return "Independent-Holdout"


def selection_rank(
    partition: str, task: str, question_id: str, image_hash: str
) -> str:
    """Return the preregistered stable order used within one task bucket."""

    payload = f"{NAMESPACE}|{partition}|{task}|{question_id}|{image_hash}"
    return hashlib.sha256(payload.encode()).hexdigest()


def select_partition(
    frame: pd.DataFrame, partition: str, per_task: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select balanced QA rows while enforcing global image uniqueness."""

    candidates: dict[str, list[dict[str, Any]]] = {task: [] for task in TASK_ORDER}
    for row in frame.to_dict("records"):
        # Official empty placeholders cannot supervise VQA and are skipped before rank-based
        # replacement. This is a qualification rule, not a model-informed sample choice.
        if not str(row["question_sha256"] or "") or not bool(row["answer_present"]):
            continue
        source_task = str(row["task_category"] or "")
        if source_task not in SOURCE_TASK_MAP:
            raise ValueError(f"unknown PlantExpertVQA task category: {source_task}")
        task = SOURCE_TASK_MAP[source_task]
        rank = selection_rank(
            partition,
            task,
            str(row["question_id"]),
            str(row["image_sha256"]),
        )
        candidates[task].append(
            {
                "question_id": str(row["question_id"]),
                "question_sha256": str(row["question_sha256"]),
                "answer_sha256": str(row["answer_sha256"]),
                "image_path": str(Path(row["image_path"]).resolve()),
                "image_sha256": str(row["image_sha256"]),
                "source_task_category": source_task,
                "unified_task": task,
                "source_annotation": str(Path(row["source_annotation"]).resolve()),
                "selection_rank": rank,
            }
        )

    available = {
        task: len({record["image_sha256"] for record in records})
        for task, records in candidates.items()
    }
    selected: list[dict[str, Any]] = []
    used_images: set[str] = set()
    for task in TASK_ORDER:
        task_records = sorted(
            candidates[task],
            key=lambda record: (
                record["selection_rank"],
                record["question_id"],
                record["image_sha256"],
            ),
        )
        task_selected = 0
        for record in task_records:
            if record["image_sha256"] in used_images:
                continue
            selected.append(record)
            used_images.add(record["image_sha256"])
            task_selected += 1
            if task_selected == per_task:
                break
        if task_selected != per_task:
            raise ValueError(
                f"{partition} task {task} has only {task_selected}/{per_task} "
                "globally unique images"
            )
    return selected, available


def write_manifest(
    output_path: Path,
    partition: str,
    records: list[dict[str, Any]],
    available: dict[str, int],
    provenance: dict[str, Any],
) -> None:
    """Write one immutable metadata-only selection manifest."""

    counts = Counter(record["unified_task"] for record in records)
    payload = {
        "format_version": 1,
        "scope": "Stage3-R4 independent PlantExpertVQA metadata; no model forward",
        "namespace": NAMESPACE,
        "partition": partition,
        "source_capacity_audit": provenance["capacity_audit"],
        "preregistered_protocol": provenance["protocol"],
        "source_registry": provenance["registry"],
        "selection": {
            "partition_formula": (
                'int(SHA256("stage3-r4-independent-v1|" + image_sha256), 16) '
                "mod 100"
            ),
            "rank_formula": (
                "SHA256(namespace|partition|task|question_id|image_sha256)"
            ),
            "task_order": list(TASK_ORDER),
            "target_per_task": TASK_TARGETS[partition],
            "one_qa_per_image_content_hash": True,
            "eligibility": "nonempty normalized question and answer",
        },
        "available_unique_images_by_task_before_global_deduplication": available,
        "record_count": len(records),
        "task_counts": {task: counts[task] for task in TASK_ORDER},
        "unique_image_hash_count": len(
            {record["image_sha256"] for record in records}
        ),
        "records": records,
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite R4 manifests: {args.output_dir}")
    audit_sha = checked_sha256(
        args.capacity_audit, args.capacity_audit_sha256, "capacity audit"
    )
    protocol_sha = checked_sha256(args.protocol, args.protocol_sha256, "R4 protocol")
    audit = json.loads(args.capacity_audit.read_text())
    source_paths = {
        key: Path(value["path"])
        for key, value in audit["sources"].items()
        if key != "previous_audit"
    }
    for key, path in source_paths.items():
        checked_sha256(path, audit["sources"][key]["sha256"], key)

    registry = pd.read_parquet(source_paths["registry"])
    # Match the capacity audit exactly: historical unresolved paths have empty
    # hashes and cannot identify cache content or enter the independent pool.
    registry = registry[registry["image_sha256"].astype(bool)].copy()
    plant = registry[registry["dataset"] == "PlantExpertVQA"].copy()
    plant_train = plant[plant["split"] == "train"].copy()
    cache_hashes, cache_pair_count = cache_image_hashes(
        source_paths["stage2_cache"], registry
    )
    official_hashes = set(
        plant.loc[plant["split"].isin(("val", "test")), "image_sha256"]
    )
    cross_dataset_hashes = set(
        registry.loc[registry["dataset"] != "PlantExpertVQA", "image_sha256"]
    )
    plant_path_to_hash = build_unique_mapping(
        [
            (str(Path(path).resolve()), image_hash)
            for path, image_hash in zip(plant["image_path"], plant["image_sha256"])
        ],
        "PlantExpertVQA path registry",
    )
    stage4_train_hashes, _ = load_manifest_hashes(
        source_paths["stage4_train_manifest"], plant_path_to_hash
    )
    stage4_development_hashes, _ = load_manifest_hashes(
        source_paths["stage4_development_manifest"], plant_path_to_hash
    )
    excluded_hashes = (
        cache_hashes
        | official_hashes
        | cross_dataset_hashes
        | stage4_train_hashes
        | stage4_development_hashes
    )
    safe_hashes = set(plant_train["image_sha256"]) - excluded_hashes
    if len(safe_hashes) != audit["counts"]["after_stage4_development_exclusion"]:
        raise ValueError("recomputed safe image count differs from capacity audit")
    if stable_set_digest(safe_hashes) != audit["safe_pool_image_hash_set_sha256"]:
        raise ValueError("recomputed safe image set differs from capacity audit")
    safe_rows = plant_train[plant_train["image_sha256"].isin(safe_hashes)].copy()
    safe_rows["partition"] = safe_rows["image_sha256"].map(partition_for_hash)

    provenance = {
        "capacity_audit": {
            "path": str(args.capacity_audit.resolve()),
            "sha256": audit_sha,
        },
        "protocol": {
            "path": str(args.protocol.resolve()),
            "sha256": protocol_sha,
        },
        "registry": {
            "path": str(source_paths["registry"].resolve()),
            "sha256": audit["sources"]["registry"]["sha256"],
        },
    }
    selected_by_partition: dict[str, list[dict[str, Any]]] = {}
    available_by_partition: dict[str, dict[str, int]] = {}
    for partition, target in TASK_TARGETS.items():
        selected, available = select_partition(
            safe_rows[safe_rows["partition"] == partition], partition, target
        )
        selected_by_partition[partition] = selected
        available_by_partition[partition] = available

    selected_hashes = {
        partition: {record["image_sha256"] for record in records}
        for partition, records in selected_by_partition.items()
    }
    intersections = {
        "train_calibration": len(
            selected_hashes["Independent-Train"]
            & selected_hashes["Independent-Calibration"]
        ),
        "train_holdout": len(
            selected_hashes["Independent-Train"]
            & selected_hashes["Independent-Holdout"]
        ),
        "calibration_holdout": len(
            selected_hashes["Independent-Calibration"]
            & selected_hashes["Independent-Holdout"]
        ),
    }
    if any(intersections.values()):
        raise ValueError(f"R4 manifest image leakage detected: {intersections}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    filenames = {
        "Independent-Train": "independent_train_manifest.json",
        "Independent-Calibration": "independent_calibration_manifest.json",
        "Independent-Holdout": "independent_holdout_manifest.json",
    }
    manifest_paths: dict[str, dict[str, Any]] = {}
    for partition, filename in filenames.items():
        output_path = args.output_dir / filename
        write_manifest(
            output_path,
            partition,
            selected_by_partition[partition],
            available_by_partition[partition],
            provenance,
        )
        manifest_paths[partition] = {
            "path": str(output_path.resolve()),
            "sha256": sha256_file(output_path),
            "record_count": len(selected_by_partition[partition]),
        }

    selected_union = set().union(*selected_hashes.values())
    audit_payload = {
        "format_version": 1,
        "stage": "Stage3-R4 independent manifest freeze",
        "namespace": NAMESPACE,
        "passed": True,
        "sources": provenance,
        "capacity_reproduction": {
            "safe_unique_image_hash_count": len(safe_hashes),
            "safe_qa_row_count": len(safe_rows),
            "safe_pool_image_hash_set_sha256": stable_set_digest(safe_hashes),
            "cache_pair_count": cache_pair_count,
        },
        "manifests": manifest_paths,
        "checks": {
            "all_targets_filled": all(
                len(selected_by_partition[partition])
                == TASK_TARGETS[partition] * len(TASK_ORDER)
                for partition in TASK_TARGETS
            ),
            "partition_image_hashes_disjoint": not any(intersections.values()),
            "selected_images_belong_to_safe_pool": selected_union <= safe_hashes,
            "selected_images_exclude_shared_cache": not selected_union & cache_hashes,
            "selected_images_exclude_official_val_test": not selected_union
            & official_hashes,
            "selected_images_exclude_cross_dataset_duplicates": not selected_union
            & cross_dataset_hashes,
            "selected_images_exclude_stage4_train": not selected_union
            & stage4_train_hashes,
            "selected_images_exclude_stage4_development": not selected_union
            & stage4_development_hashes,
            "all_selected_questions_and_answers_nonempty": all(
                record["question_sha256"] and record["answer_sha256"]
                for records in selected_by_partition.values()
                for record in records
            ),
        },
        "partition_intersection_counts": intersections,
        "selected_unique_image_hash_count": len(selected_union),
        "model_forward_count": 0,
        "retained_or_sealed_test_forward_count": 0,
        "holdout_model_forward_count": 0,
    }
    if not all(audit_payload["checks"].values()):
        raise AssertionError(f"R4 boundary audit failed: {audit_payload['checks']}")
    audit_path = args.output_dir / "data_boundary_audit.json"
    audit_path.write_text(
        json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n"
    )
    lock = {
        "format_version": 2,
        "stage": "Stage3-R4 manifest lock with nonempty VQA qualification",
        "namespace": NAMESPACE,
        "protocol_sha256": protocol_sha,
        "capacity_audit_sha256": audit_sha,
        "data_boundary_audit": {
            "path": str(audit_path.resolve()),
            "sha256": sha256_file(audit_path),
        },
        "manifests": manifest_paths,
    }
    lock_path = args.output_dir / "manifest_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
