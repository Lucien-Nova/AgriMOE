#!/usr/bin/env python3
"""Audit unused PlantExpertVQA capacity for a possible Stage 3 Revision 4."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--stage4-train-manifest", type=Path, required=True)
    parser.add_argument("--stage4-development-manifest", type=Path, required=True)
    parser.add_argument("--previous-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def stable_set_digest(values: set[str]) -> str:
    """Fingerprint a set without publishing or freezing a sample manifest."""

    payload = "".join(f"{value}\n" for value in sorted(values)).encode()
    return hashlib.sha256(payload).hexdigest()


def canonical_cddm_key(image_path: str) -> str:
    """Recover the CDDM pair key stored in the immutable Stage 2 cache."""

    marker = "/CDDM-images/images/"
    normalized = image_path.replace("\\", "/")
    if marker not in normalized:
        raise ValueError(f"unexpected CDDM image path: {image_path}")
    return normalized.split(marker, maxsplit=1)[1]


def build_unique_mapping(pairs: list[tuple[str, str]], label: str) -> dict[str, str]:
    """Build a one-to-one source-key to content-hash mapping and reject ambiguity."""

    grouped: dict[str, set[str]] = {}
    for key, image_hash in pairs:
        grouped.setdefault(key, set()).add(image_hash)
    ambiguous = {key: hashes for key, hashes in grouped.items() if len(hashes) != 1}
    if ambiguous:
        first_key = next(iter(ambiguous))
        raise ValueError(
            f"{label} contains {len(ambiguous)} ambiguous keys; first={first_key}"
        )
    return {key: next(iter(hashes)) for key, hashes in grouped.items()}


def cache_image_hashes(cache_path: Path, registry: pd.DataFrame) -> tuple[set[str], int]:
    """Resolve cache pair IDs to registry hashes without materializing cached tensors."""

    plant = registry[registry["dataset"] == "PlantExpertVQA"]
    cddm = registry[registry["dataset"] == "CDDM"]
    plant_mapping = build_unique_mapping(
        [
            (PurePosixPath(path.replace("\\", "/")).name, image_hash)
            for path, image_hash in zip(plant["image_path"], plant["image_sha256"])
        ],
        "PlantExpertVQA registry",
    )
    cddm_mapping = build_unique_mapping(
        [
            (canonical_cddm_key(path), image_hash)
            for path, image_hash in zip(cddm["image_path"], cddm["image_sha256"])
        ],
        "CDDM registry",
    )

    payload = load_private_mmap_cache(cache_path)
    samples = [*payload["train"], *payload["val"]]
    pair_ids = [sample.stage2.pair_id for sample in samples]
    if any(pair_id is None for pair_id in pair_ids):
        raise ValueError("Stage 2 cache contains a missing pair_id")
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Stage 2 cache pair IDs are not globally unique")

    resolved = set()
    for pair_id in pair_ids:
        if pair_id.startswith("plant-expert-image:"):
            key = pair_id.removeprefix("plant-expert-image:")
            mapping = plant_mapping
        elif pair_id.startswith("cddm-image:"):
            key = pair_id.removeprefix("cddm-image:")
            mapping = cddm_mapping
        else:
            raise ValueError(f"unknown Stage 2 cache pair_id: {pair_id}")
        try:
            resolved.add(mapping[key])
        except KeyError as error:
            raise ValueError(f"cache pair_id is absent from registry: {pair_id}") from error
    return resolved, len(pair_ids)


def load_manifest_hashes(path: Path, plant_path_to_hash: dict[str, str]) -> tuple[set[str], int]:
    """Resolve one retained Stage 4 manifest to image-content hashes."""

    payload = json.loads(path.read_text())
    records = payload.get("records")
    if not isinstance(records, list) or payload.get("record_count") != len(records):
        raise ValueError(f"invalid Stage 4 manifest record count: {path}")
    image_hashes = set()
    for record in records:
        reference = str(Path(record["image_reference"]).resolve())
        try:
            image_hashes.add(plant_path_to_hash[reference])
        except KeyError as error:
            raise ValueError(
                f"Stage 4 image reference is absent from registry: {reference}"
            ) from error
    return image_hashes, len(records)


def task_counts(frame: pd.DataFrame, column: str) -> dict[str, int]:
    """Return deterministic category counts for JSON reporting."""

    counts = Counter(str(value) for value in frame[column].fillna(""))
    return dict(sorted(counts.items()))


def main() -> None:
    args = parse_args()
    paths = (
        args.registry,
        args.cache,
        args.stage4_train_manifest,
        args.stage4_development_manifest,
        args.previous_audit,
    )
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.output}")
    observed_cache_sha = sha256_file(args.cache)
    if observed_cache_sha != args.cache_sha256:
        raise ValueError("Stage 2 cache SHA-256 does not match its formal lock")

    registry = pd.read_parquet(args.registry)
    required_columns = {
        "dataset",
        "split",
        "question_id",
        "image_path",
        "image_sha256",
        "task_category",
    }
    missing = required_columns - set(registry.columns)
    if missing:
        raise ValueError(f"registry is missing columns: {sorted(missing)}")
    registry = registry[registry["image_sha256"].astype(bool)].copy()
    plant = registry[registry["dataset"] == "PlantExpertVQA"].copy()
    plant_train = plant[plant["split"] == "train"].copy()
    if plant_train.empty:
        raise ValueError("PlantExpertVQA Train registry is empty")

    cache_hashes, cache_pair_count = cache_image_hashes(args.cache, registry)
    official_val_test_hashes = set(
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
    stage4_train_hashes, stage4_train_records = load_manifest_hashes(
        args.stage4_train_manifest, plant_path_to_hash
    )
    stage4_development_hashes, stage4_development_records = load_manifest_hashes(
        args.stage4_development_manifest, plant_path_to_hash
    )

    initial_hashes = set(plant_train["image_sha256"])
    after_cache = initial_hashes - cache_hashes
    after_official = after_cache - official_val_test_hashes
    after_cross_dataset = after_official - cross_dataset_hashes
    after_stage4_train = after_cross_dataset - stage4_train_hashes
    final_hashes = after_stage4_train - stage4_development_hashes
    safe_rows = plant_train[plant_train["image_sha256"].isin(final_hashes)]

    previous = json.loads(args.previous_audit.read_text())
    reproduced_v1 = {
        "plant_train_unique_images": len(initial_hashes),
        "after_cache_exclusion": len(after_cache),
        "after_official_val_test_exclusion": len(after_official),
        "after_cross_dataset_exclusion": len(after_cross_dataset),
        "safe_qa_row_count": int(
            plant_train[plant_train["image_sha256"].isin(after_cross_dataset)].shape[0]
        ),
    }
    expected_v1 = {
        **previous["counts"],
        "safe_qa_row_count": previous["safe_qa_row_count"],
    }
    v1_reproduced = reproduced_v1 == expected_v1
    if not v1_reproduced:
        raise ValueError(
            f"v1 audit was not reproduced: expected={expected_v1}, observed={reproduced_v1}"
        )

    report: dict[str, Any] = {
        "format_version": 2,
        "scope": "Read-only capacity audit for a possible Stage3-R4 independent development pool",
        "sources": {
            "registry": {
                "path": str(args.registry.resolve()),
                "sha256": sha256_file(args.registry),
            },
            "stage2_cache": {
                "path": str(args.cache.resolve()),
                "sha256": observed_cache_sha,
            },
            "stage4_train_manifest": {
                "path": str(args.stage4_train_manifest.resolve()),
                "sha256": sha256_file(args.stage4_train_manifest),
            },
            "stage4_development_manifest": {
                "path": str(args.stage4_development_manifest.resolve()),
                "sha256": sha256_file(args.stage4_development_manifest),
            },
            "previous_audit": {
                "path": str(args.previous_audit.resolve()),
                "sha256": sha256_file(args.previous_audit),
            },
        },
        "checks": {
            "previous_v1_counts_reproduced": v1_reproduced,
            "cache_pair_ids_globally_unique": True,
            "all_cache_pairs_resolved_to_registry_hashes": True,
            "all_stage4_records_resolved_to_registry_hashes": True,
        },
        "cache_pair_count": cache_pair_count,
        "cache_image_hash_count": len(cache_hashes),
        "stage4": {
            "train_record_count": stage4_train_records,
            "train_unique_image_hash_count": len(stage4_train_hashes),
            "development_record_count": stage4_development_records,
            "development_unique_image_hash_count": len(stage4_development_hashes),
        },
        "counts": {
            "plant_train_unique_images": len(initial_hashes),
            "after_cache_exclusion": len(after_cache),
            "after_official_val_test_exclusion": len(after_official),
            "after_cross_dataset_exclusion": len(after_cross_dataset),
            "after_stage4_train_exclusion": len(after_stage4_train),
            "after_stage4_development_exclusion": len(final_hashes),
        },
        "stage4_incremental_exclusions": {
            "train_unique_images_removed_from_v1_safe_pool": len(
                after_cross_dataset - after_stage4_train
            ),
            "development_unique_images_removed_after_train": len(
                after_stage4_train - final_hashes
            ),
        },
        "safe_qa_row_count": int(len(safe_rows)),
        "safe_unique_question_count": int(safe_rows["question_id"].nunique()),
        "safe_unique_images_by_task_category": task_counts(
            safe_rows.drop_duplicates(["image_sha256", "task_category"]),
            "task_category",
        ),
        "safe_qa_rows_by_task_category": task_counts(safe_rows, "task_category"),
        "safe_pool_image_hash_set_sha256": stable_set_digest(final_hashes),
        "exclusions": [
            "all Stage2/Stage3 shared-cache Train+Development image hashes",
            "PlantExpertVQA official Val/Test image hashes",
            "all non-PlantExpertVQA registry image hashes",
            "all retained Stage4 PlantExpertVQA Train/Development image hashes",
        ],
        "test_metadata_use": (
            "content hashes used only for exclusion; no labels or answers inspected"
        ),
        "model_forward_count": 0,
        "retained_or_sealed_test_forward_count": 0,
        "manifest_frozen": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
