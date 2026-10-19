#!/usr/bin/env python3
"""Build and audit the complete Plant image exclusion boundary for W19."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import torch

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.audit_stage3_r4_independent_pool import build_unique_mapping

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATUS = "W19A3_COMPLETE_PLANT_IMAGE_BOUNDARY_AUDIT_PREREGISTERED"
RETRY_STATUS = "W19A3_COMPLETE_PLANT_IMAGE_BOUNDARY_AUDIT_V2_PREREGISTERED"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORKSPACE_ROOT / path


def verify_file(path: Path, expected: str, name: str) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {name}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{name} SHA-256 mismatch: {observed} != {expected}")
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the audit protocol, parent and every identity source before intersections."""

    protocol_audit = verify_file(args.protocol.resolve(), args.protocol_sha256, "protocol")
    protocol_document = json.loads(args.protocol.read_text())
    retry_audit = None
    if protocol_document.get("status") == RETRY_STATUS:
        parent = protocol_document["parent_protocol"]
        parent_path = resolve_path(parent["path"])
        parent_protocol_audit = verify_file(parent_path, parent["sha256"], "W19-A3 parent protocol")
        protocol = json.loads(parent_path.read_text())
        if protocol.get("status") != parent["required_status"]:
            raise ValueError("W19-A3 retry parent protocol status differs")
        failed = protocol_document["failed_attempt"]
        failed_audits = {}
        for name in (
            "audit_report",
            "complete_registry",
            "exact_uft_records",
            "excluded_hashes",
            "log",
        ):
            specification = failed[name]
            failed_audits[name] = verify_file(
                resolve_path(specification["path"]), specification["sha256"], f"failed {name}"
            )
        failed_report = json.loads(resolve_path(failed["audit_report"]["path"]).read_text())
        if failed_report.get("status") != failed["audit_report"]["required_status"]:
            raise ValueError("W19-A3 retry failed-report status differs")
        failed_runner = failed_report["artifact_audit"]["implementation"][
            "scripts/audit_uft_r2s_w19a3_image_boundary.py"
        ]["sha256"]
        if failed_runner != failed["implementation_sha256"]:
            raise ValueError("W19-A3 retry failed-runner identity differs")
        retry_audit = {
            "protocol": protocol_document,
            "parent_protocol": parent_protocol_audit,
            "failed_artifacts": failed_audits,
        }
        protocol = dict(protocol)
        protocol["_engineering_retry"] = protocol_document
        expected_output = resolve_path(protocol_document["retry_execution"]["output_directory"])
    else:
        protocol = protocol_document
        expected_output = resolve_path(protocol["outputs"]["directory"])
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A3")
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W19-A3 output directory differs from the preregistration")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W19-A3 output: {args.output_dir}")

    parent = protocol["parent"]
    parent_path = resolve_path(parent["path"])
    parent_audit = verify_file(parent_path, parent["sha256"], "W19-A3 parent")
    if json.loads(parent_path.read_text()).get("status") != parent["required_status"]:
        raise ValueError("W19-A3 parent has not confirmed visual-chain divergence")

    runtime_audit = {
        name: verify_file(resolve_path(specification["path"]), specification["sha256"], name)
        for name, specification in protocol["runtime_inputs"].items()
    }
    implementation_audit = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation_audit[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation_audit[relative] = verify_file(path, expected, relative)
    audit = {
        "protocol": protocol_audit,
        "parent": parent_audit,
        "runtime_inputs": runtime_audit,
        "implementation": implementation_audit,
    }
    if retry_audit is not None:
        audit["engineering_retry"] = retry_audit
    return protocol, audit


def load_registry(
    path: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, str],
    dict[str, tuple[str, ...]],
    dict[str, str],
    set[str],
]:
    """Build one-to-one path and basename mappings from the locked formal registry."""

    columns = ["dataset", "split", "image_path", "image_sha256"]
    frame = pd.read_parquet(path, columns=columns)
    observed = frame[frame["image_sha256"].astype(bool)].copy()
    plant = observed[
        (frame["dataset"] == "PlantExpertVQA") & frame["image_sha256"].astype(bool)
    ].copy()
    path_pairs = [
        (str(Path(path).resolve()), str(image_hash))
        for path, image_hash in zip(plant["image_path"], plant["image_sha256"])
    ]
    path_to_hash = build_unique_mapping(path_pairs, "Plant formal-registry paths")
    basename_to_hash = build_unique_mapping(
        [
            (PurePosixPath(path.replace("\\", "/")).name, image_hash)
            for path, image_hash in path_pairs
        ],
        "Plant formal-registry basenames",
    )
    paths_by_hash: dict[str, set[str]] = defaultdict(set)
    for path, image_hash in zip(observed["image_path"], observed["image_sha256"]):
        paths_by_hash[str(image_hash)].add(str(Path(path).resolve()))
    canonical_paths = {
        image_hash: tuple(sorted(paths)) for image_hash, paths in paths_by_hash.items()
    }
    plant_hashes = set(str(value) for value in plant["image_sha256"])
    non_plant_hashes = set(
        str(value)
        for value in observed.loc[observed["dataset"] != "PlantExpertVQA", "image_sha256"]
    )
    return (
        observed,
        plant,
        path_to_hash,
        canonical_paths,
        basename_to_hash,
        plant_hashes & non_plant_hashes,
    )


def load_stage2_plant_hashes(
    path: Path, basename_to_hash: dict[str, str]
) -> tuple[dict[str, set[str]], dict[str, Any]]:
    """Resolve only Plant pair IDs from the inherited private Stage2 mmap cache."""

    payload = load_private_mmap_cache(path)
    source_sets: dict[str, set[str]] = {}
    pair_counts = {}
    for partition in ("train", "val"):
        hashes = set()
        pairs = []
        for sample in payload[partition]:
            pair_id = sample.stage2.pair_id
            if pair_id is None:
                raise ValueError("Stage2 cache contains a missing pair_id")
            if not pair_id.startswith("plant-expert-image:"):
                continue
            key = pair_id.removeprefix("plant-expert-image:")
            try:
                hashes.add(basename_to_hash[key])
            except KeyError as error:
                raise ValueError(f"Stage2 Plant pair is absent from registry: {pair_id}") from error
            pairs.append(pair_id)
        if len(pairs) != len(set(pairs)):
            raise ValueError(f"Stage2 {partition} contains duplicate Plant pair IDs")
        name = "stage2_formal_train" if partition == "train" else "stage2_formal_development"
        source_sets[name] = hashes
        pair_counts[name] = len(pairs)
    return source_sets, {"plant_pair_counts": pair_counts}


def checked_manifest_records(
    protocol: dict[str, Any], input_name: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    specification = protocol["runtime_inputs"][input_name]
    payload = json.loads(resolve_path(specification["path"]).read_text())
    records = payload.get("records")
    if not isinstance(records, list):
        raise ValueError(f"{input_name} contains no record list")
    expected = int(specification["expected_record_count"])
    if len(records) != expected:
        raise ValueError(f"{input_name} record count differs: {len(records)} != {expected}")
    embedded_count = payload.get("record_count")
    if embedded_count is not None and int(embedded_count) != len(records):
        raise ValueError(f"{input_name} embedded record count differs")
    return records, {"record_count": len(records)}


def path_manifest_hashes(
    records: list[dict[str, Any]], path_to_hash: dict[str, str], input_name: str
) -> tuple[set[str], dict[str, Any]]:
    hashes = set()
    for record in records:
        reference = str(Path(record["image_reference"]).resolve())
        try:
            hashes.add(path_to_hash[reference])
        except KeyError as error:
            raise ValueError(
                f"{input_name} path is absent from formal registry: {reference}"
            ) from error
    return hashes, {"unique_image_hash_count": len(hashes)}


def direct_manifest_hashes(
    records: list[dict[str, Any]], input_name: str
) -> tuple[set[str], dict[str, Any]]:
    hashes = {str(record["image_sha256"]) for record in records}
    if any(not SHA256_PATTERN.fullmatch(value) for value in hashes):
        raise ValueError(f"{input_name} contains a malformed image SHA-256")
    return hashes, {"unique_image_hash_count": len(hashes)}


def load_local_cache_hashes(protocol: dict[str, Any]) -> tuple[dict[str, set[str]], dict[str, Any]]:
    specification = protocol["runtime_inputs"]["r2_local_feature_cache"]
    payload = torch.load(
        resolve_path(specification["path"]),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    source_sets = {}
    counts = {}
    for partition in ("train", "calibration"):
        partition_payload = payload["partitions"][partition]
        sample_ids = tuple(str(value) for value in partition_payload["sample_ids"])
        values = tuple(str(value) for value in partition_payload["image_sha256"])
        expected = int(specification[f"expected_{partition}_count"])
        if len(values) != expected or len(sample_ids) != expected:
            raise ValueError(f"local cache {partition} count differs")
        by_dataset: dict[str, set[str]] = defaultdict(set)
        sample_counts: dict[str, int] = defaultdict(int)
        for sample_id, image_hash in zip(sample_ids, values):
            if sample_id.startswith("r2s-plant:"):
                dataset = "plant"
            elif sample_id.startswith("r2s-cddm:"):
                dataset = "cddm"
            else:
                raise ValueError(f"unknown local-cache sample prefix: {sample_id}")
            by_dataset[dataset].add(image_hash)
            sample_counts[dataset] += 1
        source_sets[f"r2_local_{partition}"] = by_dataset["plant"]
        if by_dataset["cddm"]:
            source_sets[f"r2_local_cddm_{partition}"] = by_dataset["cddm"]
        counts[partition] = {
            "sample_count": len(values),
            "unique_image_hash_count": len(set(values)),
            "sample_count_by_dataset": dict(sorted(sample_counts.items())),
            "unique_image_hash_count_by_dataset": {
                name: len(hashes) for name, hashes in sorted(by_dataset.items())
            },
        }
    return source_sets, counts


def load_expansion_cache_hashes(protocol: dict[str, Any]) -> tuple[set[str], dict[str, Any]]:
    specification = protocol["runtime_inputs"]["r2_expansion_feature_cache"]
    payload = torch.load(
        resolve_path(specification["path"]),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    records = payload["records"]
    if len(records) != int(specification["expected_record_count"]):
        raise ValueError("R2 expansion feature-cache record count differs")
    hashes = {str(record["image_sha256"]) for record in records}
    return hashes, {
        "record_count": len(records),
        "unique_image_hash_count": len(hashes),
    }


def load_exact_uft_records(
    protocol: dict[str, Any],
    path_to_hash: dict[str, str],
    stage4_records: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Resolve all 4,800 exact UFT samples through cache, JSONL and formal registry."""

    specification = protocol["runtime_inputs"]["uft_cached_training"]
    payload = torch.load(
        resolve_path(specification["path"]),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    samples = payload["groups"]["PlantExpertVQA"]
    expected = int(specification["expected_plant_sample_count"])
    if len(samples) != expected:
        raise ValueError(f"UFT Plant cache count differs: {len(samples)} != {expected}")
    sample_ids = {sample.stage2.sample_id for sample in samples}
    if len(sample_ids) != len(samples):
        raise ValueError("UFT Plant cache sample IDs are not unique")

    resolved = {}
    resolved_path = resolve_path(protocol["runtime_inputs"]["uft_resolved_train"]["path"])
    with resolved_path.open() as stream:
        for line in stream:
            record = json.loads(line)
            sample_id = str(record.get("sample_id", ""))
            if sample_id not in sample_ids:
                continue
            if record.get("dataset") != "PlantExpertVQA":
                raise ValueError("exact UFT Plant sample has a non-Plant resolved dataset")
            resolved[sample_id] = {
                "image_path": str(Path(record["image_reference"]).resolve()),
                "pair_id": str(record["pair_id"]),
            }
    if set(resolved) != sample_ids:
        raise ValueError("not every exact UFT sample maps to one resolved Train record")

    stage4_by_question = {
        str(record["question_id"]): str(Path(record["image_reference"]).resolve())
        for record in stage4_records
    }
    if len(stage4_by_question) != len(stage4_records):
        raise ValueError("Stage4 Train question IDs are not unique")
    verified_paths: dict[str, str] = {}
    exact_records = []
    prefix = "stage4-PlantExpertVQA-"
    for sample in samples:
        sample_id = sample.stage2.sample_id
        question_id = sample_id.removeprefix(prefix)
        if not sample_id.startswith(prefix):
            raise ValueError(f"unexpected UFT Plant sample ID: {sample_id}")
        resolved_record = resolved[sample_id]
        stage4_path = stage4_by_question.get(question_id)
        if stage4_path is None or stage4_path != resolved_record["image_path"]:
            raise ValueError("UFT cache, resolved JSONL and Stage4 manifest image paths differ")
        if sample.stage2.pair_id != resolved_record["pair_id"]:
            raise ValueError("UFT cached and resolved pair IDs differ")
        try:
            image_hash = path_to_hash[stage4_path]
        except KeyError as error:
            raise ValueError(
                f"exact UFT path is absent from formal registry: {stage4_path}"
            ) from error
        if stage4_path not in verified_paths:
            observed = sha256_file(Path(stage4_path))
            if observed != image_hash:
                raise ValueError(f"exact UFT raw content differs from registry: {stage4_path}")
            verified_paths[stage4_path] = observed
        exact_records.append(
            {
                "sample_id": sample_id,
                "question_id": question_id,
                "pair_id": str(sample.stage2.pair_id),
                "image_path": stage4_path,
                "image_sha256": image_hash,
            }
        )
    exact_records.sort(key=lambda record: record["sample_id"])
    return exact_records, {
        "sample_count": len(exact_records),
        "unique_image_path_count": len(verified_paths),
        "unique_image_hash_count": len({record["image_sha256"] for record in exact_records}),
        "raw_file_content_verified_count": len(verified_paths),
    }


def verify_w18d_raw_content(records: list[dict[str, Any]]) -> dict[str, int]:
    verified = {}
    for record in records:
        path = str(Path(record["image_path"]).resolve())
        expected = str(record["image_sha256"])
        if path not in verified:
            observed = sha256_file(Path(path))
            if observed != expected:
                raise ValueError(f"W18-D raw content differs from manifest: {path}")
            verified[path] = observed
    return {
        "unique_image_path_count": len(verified),
        "raw_file_content_verified_count": len(verified),
    }


def add_memberships(memberships: dict[str, set[str]], source_name: str, hashes: set[str]) -> None:
    for image_hash in hashes:
        memberships[image_hash].add(source_name)


def overlap_report(candidate: set[str], lineage: set[str]) -> dict[str, Any]:
    overlap = sorted(candidate & lineage)
    return {"count": len(overlap), "image_sha256": overlap}


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    inputs = protocol["runtime_inputs"]
    (
        registry_frame,
        plant_registry_frame,
        path_to_hash,
        paths_by_hash,
        basename_to_hash,
        cross_dataset_collision_hashes,
    ) = load_registry(resolve_path(inputs["formal_registry"]["path"]))

    source_sets, source_audit = load_stage2_plant_hashes(
        resolve_path(inputs["stage2_formal_cache"]["path"]), basename_to_hash
    )
    stage4_train_records, stage4_train_audit = checked_manifest_records(
        protocol, "stage4_train_manifest"
    )
    stage4_train, stage4_train_hash_audit = path_manifest_hashes(
        stage4_train_records, path_to_hash, "stage4_train_manifest"
    )
    source_sets["stage4_train"] = stage4_train
    source_audit["stage4_train"] = stage4_train_audit | stage4_train_hash_audit
    stage4_development_records, stage4_development_audit = checked_manifest_records(
        protocol, "stage4_development_manifest"
    )
    stage4_development, stage4_development_hash_audit = path_manifest_hashes(
        stage4_development_records, path_to_hash, "stage4_development_manifest"
    )
    source_sets["stage4_development"] = stage4_development
    source_audit["stage4_development"] = stage4_development_audit | stage4_development_hash_audit

    uft_admission_records, uft_admission_audit = checked_manifest_records(
        protocol, "uft_plant_admission_manifest"
    )
    uft_admission, uft_admission_hash_audit = path_manifest_hashes(
        uft_admission_records, path_to_hash, "uft_plant_admission_manifest"
    )
    source_sets["uft_plant_admission"] = uft_admission
    source_audit["uft_plant_admission"] = uft_admission_audit | uft_admission_hash_audit

    direct_sources = {
        "r4_train": "r4_train_manifest",
        "r4_calibration": "r4_calibration_manifest",
        "r4_holdout": "r4_holdout_manifest",
        "r2_train": "r2_train_manifest",
        "r2_calibration": "r2_calibration_manifest",
        "w13_confirmation": "w13_confirmation_manifest",
        "w15_confirmation": "w15_confirmation_manifest",
        "w18d_confirmation": "w18d_confirmation_manifest",
    }
    direct_records = {}
    for source_name, input_name in direct_sources.items():
        records, record_audit = checked_manifest_records(protocol, input_name)
        hashes, hash_audit = direct_manifest_hashes(records, input_name)
        source_sets[source_name] = hashes
        source_audit[source_name] = record_audit | hash_audit
        direct_records[source_name] = records

    local_sets, local_audit = load_local_cache_hashes(protocol)
    source_sets.update(local_sets)
    source_audit["r2_local_feature_cache"] = local_audit
    source_sets["formal_registry_cross_dataset_collision"] = cross_dataset_collision_hashes
    source_audit["formal_registry_cross_dataset_collision"] = {
        "unique_image_hash_count": len(cross_dataset_collision_hashes)
    }
    expansion_hashes, expansion_audit = load_expansion_cache_hashes(protocol)
    source_sets["r2_expansion_feature_cache"] = expansion_hashes
    source_audit["r2_expansion_feature_cache"] = expansion_audit

    exact_records, exact_audit = load_exact_uft_records(
        protocol, path_to_hash, stage4_train_records
    )
    exact_uft = {record["image_sha256"] for record in exact_records}
    source_sets["exact_uft_u01_u2_train"] = exact_uft
    source_audit["exact_uft_u01_u2_train"] = exact_audit
    source_audit["w18d_raw_content"] = verify_w18d_raw_content(direct_records["w18d_confirmation"])

    local_union = source_sets["r2_local_train"] | source_sets["r2_local_calibration"]
    r2_manifest_union = source_sets["r2_train"] | source_sets["r2_calibration"]
    base_lineage_names = (
        "stage2_formal_train",
        "stage2_formal_development",
        "stage4_train",
        "stage4_development",
        "r4_train",
        "r4_calibration",
        "r4_holdout",
        "r2_train",
        "r2_calibration",
        "r2_local_cddm_train",
        "formal_registry_cross_dataset_collision",
    )
    base_lineage = set().union(*(source_sets[name] for name in base_lineage_names))
    w13_lineage = base_lineage
    w15_lineage = base_lineage | source_sets["w13_confirmation"]
    w18d_lineage = w15_lineage | source_sets["w15_confirmation"]
    independence = {
        "w13_overlap_with_pre_w13_lineage": overlap_report(
            source_sets["w13_confirmation"], w13_lineage
        ),
        "w15_overlap_with_pre_w15_lineage": overlap_report(
            source_sets["w15_confirmation"], w15_lineage
        ),
        "w18d_overlap_with_pre_w18d_lineage": overlap_report(
            source_sets["w18d_confirmation"], w18d_lineage
        ),
        "w18d_overlap_with_exact_uft_online_train": overlap_report(
            source_sets["w18d_confirmation"], exact_uft
        ),
    }

    memberships: dict[str, set[str]] = defaultdict(set)
    for source_name, hashes in source_sets.items():
        add_memberships(memberships, source_name, hashes)
    all_hashes = set(memberships)
    missing_registry_hashes = sorted(all_hashes.difference(paths_by_hash))
    registry_records = [
        {
            "image_sha256": image_hash,
            "canonical_image_path": paths_by_hash[image_hash][0],
            "all_registry_paths": list(paths_by_hash[image_hash]),
            "memberships": sorted(memberships[image_hash]),
        }
        for image_hash in sorted(all_hashes)
        if image_hash in paths_by_hash
    ]

    thresholds = protocol["independence_thresholds"]
    independence_checks = {
        "w13_overlap_with_pre_w13_lineage": independence["w13_overlap_with_pre_w13_lineage"][
            "count"
        ]
        == int(thresholds["w13_overlap_with_pre_w13_lineage_must_equal"]),
        "w15_overlap_with_pre_w15_lineage": independence["w15_overlap_with_pre_w15_lineage"][
            "count"
        ]
        == int(thresholds["w15_overlap_with_pre_w15_lineage_must_equal"]),
        "w18d_overlap_with_pre_w18d_lineage": independence["w18d_overlap_with_pre_w18d_lineage"][
            "count"
        ]
        == int(thresholds["w18d_overlap_with_pre_w18d_lineage_must_equal"]),
        "w18d_overlap_with_exact_uft_online_train": independence[
            "w18d_overlap_with_exact_uft_online_train"
        ]["count"]
        == int(thresholds["w18d_overlap_with_exact_uft_online_train_must_equal"]),
    }
    engineering_checks = {
        "exact_uft_plant_sample_count": exact_audit["sample_count"]
        == int(protocol["acceptance"]["exact_uft_plant_sample_count"]),
        "stage4_train_equals_uft_admission": stage4_train == uft_admission,
        "exact_uft_is_subset_of_stage4_train": exact_uft <= stage4_train,
        "local_cache_hashes_are_covered_by_r2_manifests": local_union <= r2_manifest_union,
        "expansion_cache_hashes_are_covered_by_r2_train_manifest": expansion_hashes
        <= source_sets["r2_train"],
        "all_content_hashes_are_sha256": all(
            SHA256_PATTERN.fullmatch(value) for value in all_hashes
        ),
        "all_lineage_hashes_have_a_registry_path": not missing_registry_hashes,
        "output_records_sorted_by_image_sha256": [
            record["image_sha256"] for record in registry_records
        ]
        == sorted(record["image_sha256"] for record in registry_records),
        "exact_uft_raw_file_hashes_match_registry": exact_audit["raw_file_content_verified_count"]
        == exact_audit["unique_image_path_count"],
        "w18d_raw_file_hashes_match_manifest": source_audit["w18d_raw_content"][
            "raw_file_content_verified_count"
        ]
        == source_audit["w18d_raw_content"]["unique_image_path_count"],
        "model_forwards": int(protocol["acceptance"]["model_forwards"]) == 0,
        "parameter_updates": int(protocol["acceptance"]["parameter_updates"]) == 0,
    }
    engineering_passed = all(engineering_checks.values())
    w18d_independent = (
        independence_checks["w18d_overlap_with_pre_w18d_lineage"]
        and independence_checks["w18d_overlap_with_exact_uft_online_train"]
    )
    if not engineering_passed:
        status = "W19A3_COMPLETE_PLANT_IMAGE_BOUNDARY_AUDIT_FAILED"
        next_action = "repair identity mapping before constructing any confirmation"
    elif not w18d_independent:
        status = "W19A3_W18D_INDEPENDENCE_INVALIDATED"
        next_action = (
            "preserve W18-D as consumed development evidence and build a new content-disjoint "
            "confirmation before W19-B"
        )
    else:
        status = "W19A3_COMPLETE_PLANT_IMAGE_BOUNDARY_AUDIT_PASSED"
        next_action = "use the complete exclusion registry to freeze W19-B identities"

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_names = protocol["outputs"]
    registry_path = args.output_dir / output_names["complete_registry"]
    exact_path = args.output_dir / output_names["exact_uft_records"]
    exclusion_path = args.output_dir / output_names["sorted_exclusion_hashes"]
    atomic_write_json(
        registry_path,
        {
            "format_version": 1,
            "scope": "Complete consumed Plant image-content exclusion registry",
            "record_count": len(registry_records),
            "records": registry_records,
        },
    )
    atomic_write_json(
        exact_path,
        {
            "format_version": 1,
            "scope": "Exact UFT cached and online Plant Train sample identities",
            "record_count": len(exact_records),
            "records": exact_records,
        },
    )
    exclusion_path.write_text("".join(f"{value}\n" for value in sorted(all_hashes)))
    output_artifacts = {
        "complete_registry": {
            "path": str(registry_path.resolve()),
            "sha256": sha256_file(registry_path),
            "record_count": len(registry_records),
        },
        "exact_uft_records": {
            "path": str(exact_path.resolve()),
            "sha256": sha256_file(exact_path),
            "record_count": len(exact_records),
        },
        "sorted_exclusion_hashes": {
            "path": str(exclusion_path.resolve()),
            "sha256": sha256_file(exclusion_path),
            "record_count": len(all_hashes),
        },
    }
    report = {
        "format_version": 1,
        "scope": protocol.get("_engineering_retry", {}).get("scope", protocol["scope"]),
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "registry_audit": {
            "formal_registry_row_count": len(registry_frame),
            "formal_registry_plant_row_count": len(plant_registry_frame),
            "formal_registry_unique_hash_count": len(paths_by_hash),
            "complete_exclusion_hash_count": len(all_hashes),
            "missing_registry_hash_count": len(missing_registry_hashes),
            "missing_registry_hashes": missing_registry_hashes,
        },
        "source_audit": source_audit,
        "source_unique_image_counts": {
            name: len(hashes) for name, hashes in sorted(source_sets.items())
        },
        "independence_audit": independence,
        "independence_checks": independence_checks,
        "engineering_checks": engineering_checks,
        "decision": {
            "engineering_passed": engineering_passed,
            "w13_independent": independence_checks["w13_overlap_with_pre_w13_lineage"],
            "w15_independent": independence_checks["w15_overlap_with_pre_w15_lineage"],
            "w18d_independent": w18d_independent,
            "next": next_action,
        },
        "outputs": output_artifacts,
        "policy_audit": {
            "model_forwards": 0,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "new_confirmation_selected": False,
            "model_outputs_used": False,
            "answer_text_used_for_selection": False,
            "engineering_retry": (
                {
                    "failed_attempt_preserved": True,
                    "authorized_corrections": protocol["_engineering_retry"][
                        "authorized_corrections"
                    ],
                }
                if "_engineering_retry" in protocol
                else None
            ),
        },
    }
    report_path = args.output_dir / output_names["audit_report"]
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
