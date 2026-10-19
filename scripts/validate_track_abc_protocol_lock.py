#!/usr/bin/env python3
"""Validate the frozen Track A/B/C protocol without running sealed evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT = (
    PROJECT_ROOT
    / "configs/formal_comparisons/stage2/track_abc_protocol_lock_v1.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs/formal_comparisons_v1/protocol_locks/track_abc_pre_execution_lock_v1.json"
)


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest so large manifests do not fill memory twice."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_contract_path(value: str, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve all protocol paths relative to the AgriMoE implementation root."""

    path = Path(value)
    return path if path.is_absolute() else (project_root / path).resolve()


def manifest_records(path: Path) -> list[dict[str, Any]]:
    """Read either a bare list or a retained-manifest records container."""

    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    for key in ("records", "samples"):
        records = payload.get(key)
        if isinstance(records, list):
            return records
    raise ValueError(f"manifest has no record list: {path}")


def record_image_keys(record: dict[str, Any]) -> set[str]:
    """Extract stable image identities from training and retained formats."""

    keys = set()
    for field in ("image_key", "image_reference"):
        value = record.get(field)
        if value:
            keys.add(str(value))
    for image in record.get("images", []):
        if isinstance(image, dict):
            value = image.get("sha256") or image.get("path")
        else:
            value = image
        if value:
            keys.add(str(value))
    return keys


def validate_manifest(entry: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Verify one manifest's immutable identity and declared record count."""

    path = resolve_contract_path(entry["path"], project_root)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha256 = file_sha256(path)
    if actual_sha256 != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    records = manifest_records(path)
    if len(records) != entry["records"]:
        raise ValueError(f"record-count mismatch for {path}: {len(records)}")
    return {
        "dataset": entry["dataset"],
        "path": str(path),
        "sha256": actual_sha256,
        "records": len(records),
        "image_keys": set().union(*(record_image_keys(record) for record in records)),
    }


def validate_file_identity(entry: dict[str, Any], project_root: Path) -> dict[str, str]:
    """Verify a generic frozen file identity from a path/SHA pair."""

    path = resolve_contract_path(entry["path"], project_root)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha256 = file_sha256(path)
    expected = entry.get("sha256") or entry.get("weights_sha256")
    if actual_sha256 != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return {"path": str(path), "sha256": actual_sha256}


def validate_protocol(
    contract_path: Path = DEFAULT_CONTRACT,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate identities, split isolation, and the sealed-Test authorization state."""

    contract_path = contract_path.resolve()
    contract = json.loads(contract_path.read_text())
    if contract.get("sealed_test_allowed") is not False:
        raise ValueError("pre-execution protocol must keep sealed_test_allowed=false")
    authorization = contract.get("authorization", {})
    if authorization.get("sealed_test_forward_allowed") is not False:
        raise ValueError("sealed Test forward must remain forbidden in the pre-lock")

    validated: dict[str, list[dict[str, Any]]] = {}
    image_sets: dict[str, dict[str, set[str]]] = {}
    for role in ("track_b_train", "calibration", "sealed_evaluation"):
        checked_entries = []
        image_sets[role] = {}
        for entry in contract["data_contract"][role]:
            checked = validate_manifest(entry, project_root)
            image_sets[role][checked["dataset"]] = checked.pop("image_keys")
            checked_entries.append(checked)
        validated[role] = checked_entries

    # Selection data must never reuse an image from the corresponding adaptation split.
    train_calibration_overlap = {}
    for dataset, train_images in image_sets["track_b_train"].items():
        overlap = train_images & image_sets["calibration"].get(dataset, set())
        train_calibration_overlap[dataset] = len(overlap)
        if overlap:
            raise ValueError(f"{dataset} Train/Calibration image overlap: {len(overlap)}")

    initialization = contract["agrimoe_fair_initialization"]
    stage1_identity = validate_file_identity(initialization["stage1_checkpoint"], project_root)
    language_model = initialization["language_model"]
    language_model_root = resolve_contract_path(language_model["path"], project_root)
    config_identity = validate_file_identity(
        {
            "path": str(language_model_root / "config.json"),
            "sha256": language_model["config_sha256"],
        },
        project_root,
    )
    index_identity = validate_file_identity(
        {
            "path": str(language_model_root / "model.safetensors.index.json"),
            "sha256": language_model["index_sha256"],
        },
        project_root,
    )
    scoring = contract["scoring_and_statistics"]
    loader_identity = validate_file_identity(
        {"path": scoring["loader_path"], "sha256": scoring["loader_sha256"]},
        project_root,
    )
    scorer_identity = validate_file_identity(
        {"path": scoring["scorer_path"], "sha256": scoring["scorer_sha256"]},
        project_root,
    )

    if contract["track_b_budget"]["total_optimizer_updates"] != 752:
        raise ValueError("Track B optimizer-update budget drifted from 752")
    if scoring["paired_bootstrap"]["replicates"] != 10000:
        raise ValueError("formal paired bootstrap must use 10,000 replicates")

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "path": str(contract_path),
            "sha256": file_sha256(contract_path),
        },
        "state": "READY_FOR_TRACK_B_TRAINING_TEST_SEALED",
        "ready_for_training": True,
        "calibration_selection_allowed": True,
        "sealed_test_allowed": False,
        "validated_manifests": validated,
        "train_calibration_image_overlap": train_calibration_overlap,
        "initialization": {
            "stage1_checkpoint": stage1_identity,
            "qwen_config": config_identity,
            "qwen_weight_index": index_identity,
            "allowed_stage1_prefixes": initialization["allowed_stage1_prefixes"],
            "ineligible_parents": initialization["ineligible_parents"],
        },
        "implementation": {"loader": loader_identity, "scorer": scorer_identity},
        "checks": {
            "all_manifest_hashes_and_counts_match": True,
            "train_calibration_images_disjoint": True,
            "fair_agrimoe_parent_frozen": True,
            "prompt_generation_scoring_statistics_frozen": True,
            "sealed_test_forward_forbidden": True,
        },
        "next_required_lock": authorization["next_required_lock"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_protocol(args.contract)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
