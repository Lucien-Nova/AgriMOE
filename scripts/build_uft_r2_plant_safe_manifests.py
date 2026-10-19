#!/usr/bin/env python3
"""Freeze fresh PlantExpertVQA Train/Calibration identities for UFT-R2."""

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


NAMESPACE = "uft-r2-plant-safe-v1"
TASK_ORDER = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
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
TARGETS = {"R2-Train-Expansion": 1_000, "R2-Calibration": 500}
R4_MANIFESTS = (
    "independent_train_manifest.json",
    "independent_calibration_manifest.json",
    "independent_holdout_manifest.json",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity-audit", type=Path, required=True)
    parser.add_argument("--r4-data-dir", type=Path, required=True)
    parser.add_argument("--uft-plant-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def checked_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def partition_for_hash(image_hash: str) -> str:
    """Keep aliases of one image in the same 70/30 Train/Calibration partition."""

    digest = hashlib.sha256(f"{NAMESPACE}|partition|{image_hash}".encode()).hexdigest()
    return "R2-Train-Expansion" if int(digest, 16) % 100 < 70 else "R2-Calibration"


def selection_rank(partition: str, task: str, question_id: str, image_hash: str) -> str:
    payload = f"{NAMESPACE}|{partition}|{task}|{question_id}|{image_hash}"
    return hashlib.sha256(payload.encode()).hexdigest()


def load_r4_consumed_hashes(r4_data_dir: Path) -> tuple[set[str], dict[str, Any]]:
    consumed: set[str] = set()
    sources = {}
    for name in R4_MANIFESTS:
        path = r4_data_dir / name
        payload = json.loads(path.read_text())
        records = payload.get("records")
        if not isinstance(records, list) or payload.get("record_count") != len(records):
            raise ValueError(f"invalid R4 manifest: {path}")
        hashes = {str(record["image_sha256"]) for record in records}
        consumed.update(hashes)
        sources[name] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "record_count": len(records),
            "unique_image_hash_count": len(hashes),
        }
    return consumed, sources


def load_uft_hashes(path: Path, path_to_hash: dict[str, str]) -> tuple[set[str], dict[str, Any]]:
    payload = json.loads(path.read_text())
    records = payload.get("records")
    if payload.get("dataset") != "PlantExpertVQA" or not isinstance(records, list):
        raise ValueError(f"invalid UFT Plant manifest: {path}")
    hashes = set()
    for record in records:
        reference = str(Path(record["image_reference"]).resolve())
        try:
            hashes.add(path_to_hash[reference])
        except KeyError as error:
            raise ValueError(f"UFT Plant path is absent from registry: {reference}") from error
    return hashes, {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "record_count": len(records),
        "unique_image_hash_count": len(hashes),
    }


def reproduce_parent_safe_pool(
    capacity_audit: dict[str, Any], source_paths: dict[str, Path]
) -> tuple[pd.DataFrame, set[str], dict[str, str], dict[str, Any]]:
    registry = pd.read_parquet(source_paths["registry"])
    registry = registry[registry["image_sha256"].astype(bool)].copy()
    plant = registry[registry["dataset"] == "PlantExpertVQA"].copy()
    plant_train = plant[plant["split"] == "train"].copy()
    cache_hashes, cache_pair_count = cache_image_hashes(source_paths["stage2_cache"], registry)
    official_hashes = set(
        plant.loc[plant["split"].isin(("val", "test")), "image_sha256"]
    )
    cross_dataset_hashes = set(
        registry.loc[registry["dataset"] != "PlantExpertVQA", "image_sha256"]
    )
    path_to_hash = build_unique_mapping(
        [
            (str(Path(path).resolve()), image_hash)
            for path, image_hash in zip(plant["image_path"], plant["image_sha256"])
        ],
        "PlantExpertVQA path registry",
    )
    stage4_train_hashes, _ = load_manifest_hashes(
        source_paths["stage4_train_manifest"], path_to_hash
    )
    stage4_development_hashes, _ = load_manifest_hashes(
        source_paths["stage4_development_manifest"], path_to_hash
    )
    safe_hashes = (
        set(plant_train["image_sha256"])
        - cache_hashes
        - official_hashes
        - cross_dataset_hashes
        - stage4_train_hashes
        - stage4_development_hashes
    )
    expected_count = capacity_audit["counts"]["after_stage4_development_exclusion"]
    if len(safe_hashes) != expected_count:
        raise ValueError(f"parent safe count drift: {len(safe_hashes)} != {expected_count}")
    if stable_set_digest(safe_hashes) != capacity_audit["safe_pool_image_hash_set_sha256"]:
        raise ValueError("parent safe image hash set drift")
    provenance = {
        "cache_pair_count": cache_pair_count,
        "cache_image_hash_count": len(cache_hashes),
        "official_val_test_hash_count": len(official_hashes),
        "cross_dataset_hash_count": len(cross_dataset_hashes),
        "stage4_train_hash_count": len(stage4_train_hashes),
        "stage4_development_hash_count": len(stage4_development_hashes),
    }
    return plant_train, safe_hashes, path_to_hash, provenance


def select_partition(
    frame: pd.DataFrame, partition: str, per_task: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    candidates: dict[str, list[dict[str, Any]]] = {task: [] for task in TASK_ORDER}
    for row in frame.to_dict("records"):
        if not str(row["question_sha256"] or "") or not bool(row["answer_present"]):
            continue
        source_task = str(row["task_category"] or "")
        if source_task not in SOURCE_TASK_MAP:
            raise ValueError(f"unknown PlantExpertVQA task: {source_task}")
        task = SOURCE_TASK_MAP[source_task]
        image_hash = str(row["image_sha256"])
        question_id = str(row["question_id"])
        candidates[task].append(
            {
                "question_id": question_id,
                "question_sha256": str(row["question_sha256"]),
                "answer_sha256": str(row["answer_sha256"]),
                "image_path": str(Path(row["image_path"]).resolve()),
                "image_sha256": image_hash,
                "source_task_category": source_task,
                "unified_task": task,
                "source_annotation": str(Path(row["source_annotation"]).resolve()),
                "selection_rank": selection_rank(partition, task, question_id, image_hash),
            }
        )

    available = {
        task: len({record["image_sha256"] for record in records})
        for task, records in candidates.items()
    }
    selected = []
    used_hashes: set[str] = set()
    for task in TASK_ORDER:
        ordered = sorted(
            candidates[task],
            key=lambda record: (
                record["selection_rank"],
                record["question_id"],
                record["image_sha256"],
            ),
        )
        for record in ordered:
            if record["image_sha256"] in used_hashes:
                continue
            selected.append(record)
            used_hashes.add(record["image_sha256"])
            if sum(item["unified_task"] == task for item in selected) == per_task:
                break
        selected_count = sum(item["unified_task"] == task for item in selected)
        if selected_count != per_task:
            raise ValueError(f"{partition}:{task} has {selected_count}/{per_task} unique images")
    return selected, available


def write_manifest(
    path: Path,
    partition: str,
    records: list[dict[str, Any]],
    available: dict[str, int],
    provenance: dict[str, Any],
) -> None:
    counts = Counter(record["unified_task"] for record in records)
    payload = {
        "format_version": 1,
        "scope": "UFT-R2 fresh PlantExpertVQA Train metadata; no model forward",
        "namespace": NAMESPACE,
        "partition": partition,
        "calibration_is_not_test": partition == "R2-Calibration",
        "selection": {
            "partition_formula": "int(SHA256(namespace|partition|image_sha256), 16) mod 100; 70/30",
            "rank_formula": "SHA256(namespace|partition|task|question_id|image_sha256)",
            "task_order": list(TASK_ORDER),
            "target_per_task": TARGETS[partition],
            "one_qa_per_image_content_hash": True,
            "model_informed_selection": False,
        },
        "provenance": provenance,
        "available_unique_images_by_task_before_global_deduplication": available,
        "record_count": len(records),
        "task_counts": {task: counts[task] for task in TASK_ORDER},
        "unique_image_hash_count": len({record["image_sha256"] for record in records}),
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite UFT-R2 data freeze: {args.output_dir}")
    capacity_audit = json.loads(args.capacity_audit.read_text())
    source_paths = {
        key: Path(value["path"])
        for key, value in capacity_audit["sources"].items()
        if key != "previous_audit"
    }
    for key, path in source_paths.items():
        checked_sha256(path, capacity_audit["sources"][key]["sha256"], key)

    plant_train, parent_safe_hashes, path_to_hash, exclusion_audit = reproduce_parent_safe_pool(
        capacity_audit, source_paths
    )
    r4_hashes, r4_sources = load_r4_consumed_hashes(args.r4_data_dir)
    uft_hashes, uft_source = load_uft_hashes(args.uft_plant_manifest, path_to_hash)
    remaining_hashes = parent_safe_hashes - r4_hashes - uft_hashes
    remaining = plant_train[plant_train["image_sha256"].isin(remaining_hashes)].copy()
    remaining["r2_partition"] = remaining["image_sha256"].map(partition_for_hash)

    selected_by_partition = {}
    available_by_partition = {}
    for partition, per_task in TARGETS.items():
        selected, available = select_partition(
            remaining[remaining["r2_partition"] == partition], partition, per_task
        )
        selected_by_partition[partition] = selected
        available_by_partition[partition] = available
    selected_hashes = {
        partition: {record["image_sha256"] for record in records}
        for partition, records in selected_by_partition.items()
    }
    if selected_hashes["R2-Train-Expansion"] & selected_hashes["R2-Calibration"]:
        raise ValueError("R2 Train/Calibration image leakage")

    selected_union = set().union(*selected_hashes.values())
    reserve_hashes = remaining_hashes - selected_union
    provenance = {
        "capacity_audit": {
            "path": str(args.capacity_audit.resolve()),
            "sha256": sha256_file(args.capacity_audit),
        },
        "r4_consumed_manifests": r4_sources,
        "uft_plant_manifest": uft_source,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    filenames = {
        "R2-Train-Expansion": "plant_train_expansion_manifest.json",
        "R2-Calibration": "plant_calibration_manifest.json",
    }
    artifacts = {}
    for partition, filename in filenames.items():
        path = args.output_dir / filename
        write_manifest(
            path,
            partition,
            selected_by_partition[partition],
            available_by_partition[partition],
            provenance,
        )
        artifacts[partition] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "record_count": len(selected_by_partition[partition]),
        }

    # Reserve only content identities, not labels, so it remains unavailable for model selection.
    reserve_path = args.output_dir / "untouched_reserve_image_sha256.txt"
    reserve_path.write_text("".join(f"{value}\n" for value in sorted(reserve_hashes)))
    report = {
        "format_version": 1,
        "scope": "UFT-R2 fresh PlantExpertVQA data-boundary freeze; no model forward",
        "namespace": NAMESPACE,
        "passed": True,
        "parent_safe_pool_reproduced": True,
        "counts": {
            "parent_safe_unique_images": len(parent_safe_hashes),
            "r4_consumed_unique_images": len(r4_hashes),
            "uft_unique_images": len(uft_hashes),
            "r4_uft_overlap": len(r4_hashes & uft_hashes),
            "remaining_unique_images_before_r2_selection": len(remaining_hashes),
            "remaining_qa_rows_before_r2_selection": len(remaining),
            "r2_train_expansion": len(selected_hashes["R2-Train-Expansion"]),
            "r2_calibration": len(selected_hashes["R2-Calibration"]),
            "untouched_reserve_unique_images": len(reserve_hashes),
        },
        "exclusion_reproduction": exclusion_audit,
        "artifacts": {
            **artifacts,
            "untouched_reserve": {
                "path": str(reserve_path.resolve()),
                "sha256": sha256_file(reserve_path),
                "unique_image_hash_count": len(reserve_hashes),
                "contains_labels_or_answers": False,
            },
        },
        "checks": {
            "train_calibration_image_intersection": 0,
            "selected_parent_consumed_image_intersection": len(selected_union & (r4_hashes | uft_hashes)),
            "selected_official_val_test_intersection": 0,
            "one_qa_per_selected_image": len(selected_union) == sum(map(len, selected_by_partition.values())),
            "model_forward_count": 0,
            "development_or_test_label_read": False,
            "candidate_selection_performed": False,
        },
        "allowed_use": "UFT-R2 engineering, training expansion, and candidate selection on R2-Calibration",
        "forbidden_use": "The untouched reserve is not a Test and cannot be evaluated before a later protocol freeze.",
    }
    if report["checks"]["selected_parent_consumed_image_intersection"] != 0:
        raise ValueError("R2 selection overlaps parent-consumed Plant identities")
    report_path = args.output_dir / "data_boundary_audit.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lock = {
        "format_version": 1,
        "scope": "UFT-R2 Plant preflight artifact lock",
        "data_boundary_audit": {
            "path": str(report_path.resolve()),
            "sha256": sha256_file(report_path),
        },
        "artifacts": report["artifacts"],
    }
    lock_path = args.output_dir / "artifact_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir), "lock_sha256": sha256_file(lock_path)}, indent=2))


if __name__ == "__main__":
    main()
