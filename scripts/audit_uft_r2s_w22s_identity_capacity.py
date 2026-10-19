#!/usr/bin/env python3
"""Audit answer-blind capacity for the sixth content-disjoint identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import build_uft_r2s_w19a5_confirmation_manifest as selection
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22S_SIXTH_IDENTITY_CAPACITY_AUDIT_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every artifact before reading answer-blind source metadata."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22S capacity protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22S capacity audit")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22S capacity output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22S capacity output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22S capacity parent status differs: {name}")

    runtime = {}
    for name, specification in protocol["runtime_inputs"].items():
        path = resolve_workspace_path(specification["path"])
        if specification.get("is_directory"):
            if not path.is_dir():
                raise FileNotFoundError(path)
            runtime[name] = {"path": str(path.resolve()), "is_directory": True}
        else:
            runtime[name] = verify_file(path, specification["sha256"], name)
    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime,
        "implementation": implementation,
    }


def manifest_hashes(protocol: dict[str, Any], parent_name: str) -> set[str]:
    """Read only immutable image hashes from a consumed identity manifest."""

    path = resolve_workspace_path(protocol["parents"][parent_name]["path"])
    payload = json.loads(path.read_text())
    return {record["image_sha256"] for record in payload["records"]}


def allocate_quotas(
    capacities: dict[str, int],
    domains: list[str],
    categories: list[str],
    *,
    batch_size: int,
    baseline_per_cell: int,
    records_per_domain: int,
) -> dict[str, int]:
    """Redistribute only capacity-caused deficits in deterministic category order."""

    quotas = {}
    for domain in domains:
        for category in categories:
            key = f"{domain}:{category}"
            aligned_capacity = capacities[key] // batch_size * batch_size
            quotas[key] = min(baseline_per_cell, aligned_capacity)
        deficit = records_per_domain - sum(
            quotas[f"{domain}:{category}"] for category in categories
        )
        if deficit < 0 or deficit % batch_size:
            raise ValueError("W22S domain deficit is not batch aligned")
        while deficit:
            changed = False
            for category in categories:
                key = f"{domain}:{category}"
                aligned_capacity = capacities[key] // batch_size * batch_size
                if quotas[key] + batch_size <= aligned_capacity:
                    quotas[key] += batch_size
                    deficit -= batch_size
                    changed = True
                    if deficit == 0:
                        break
            if not changed:
                raise RuntimeError(f"W22S cannot redistribute the remaining domain {domain} deficit")
    return quotas


def select_with_quotas(
    candidates: dict[tuple[str, str], list[dict[str, Any]]],
    exclusion: set[str],
    domains: list[str],
    categories: list[str],
    quotas: dict[str, int],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Prove the quota map remains feasible after global image/content deduplication."""

    used_ids: set[str] = set()
    used_hashes: set[str] = set()
    selected = []
    audit: Counter[str] = Counter()
    for domain in domains:
        for category in categories:
            key = f"{domain}:{category}"
            accepted = 0
            for candidate in candidates[(domain, category)]:
                if candidate["image_id"] in used_ids:
                    audit["rejected_selected_image_id_reuse"] += 1
                    continue
                if candidate["image_sha256"] in used_hashes:
                    audit["rejected_selected_content_reuse"] += 1
                    continue
                if candidate["image_sha256"] in exclusion:
                    raise ValueError("consumed content survived W22S filtering")
                path = Path(candidate["image_path"])
                if not path.is_file() or sha256_file(path) != candidate["image_sha256"]:
                    raise ValueError(f"W22S raw image changed: {path}")
                selected.append(candidate)
                used_ids.add(candidate["image_id"])
                used_hashes.add(candidate["image_sha256"])
                accepted += 1
                if accepted == quotas[key]:
                    break
            if accepted != quotas[key]:
                raise RuntimeError(f"W22S quota infeasible after deduplication: {key}")
    return selected, audit


def identity_digest(records: list[dict[str, Any]]) -> str:
    """Hash the ordered answer-blind identity fields used by the later builder."""

    payload = [
        [
            record["question_id"],
            record["image_sha256"],
            record["domain"],
            record["question_category"],
        ]
        for record in records
    ]
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    inputs = protocol["runtime_inputs"]
    boundaries = {
        "base": set(
            resolve_workspace_path(inputs["base_exclusion"]["path"]).read_text().splitlines()
        ),
        **{
            name: manifest_hashes(protocol, parent_name)
            for name, parent_name in protocol["exclusion"]["manifest_parents"].items()
        },
    }
    pairwise = {}
    names = list(boundaries)
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            pairwise[f"{names[left]}:{names[right]}"] = len(
                boundaries[names[left]].intersection(boundaries[names[right]])
            )
    if any(pairwise.values()):
        raise ValueError(f"W22S exclusion boundaries overlap: {pairwise}")
    exclusion = set().union(*boundaries.values())

    seed = int(protocol["selection"]["seed"])
    parquet_path = resolve_workspace_path(inputs["plant_train_parquet"]["path"])
    plant_root = resolve_workspace_path(inputs["plant_root"]["path"])
    registry_path = resolve_workspace_path(inputs["formal_registry"]["path"])
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(inputs["concept_vocabulary"]["path"])
    )
    prefiltered, source_images = selection.load_image_prefilter(
        parquet_path,
        seed,
        int(protocol["selection"]["prefilter_image_count"]),
    )
    registry, registry_unique_images = selection.load_formal_registry(registry_path)
    candidates, candidate_audit = selection.collect_candidates(
        protocol,
        parquet_path,
        plant_root,
        prefiltered,
        registry,
        exclusion,
        vocabulary,
    )
    domains = list(protocol["selection"]["domains"])
    categories = list(protocol["selection"]["question_categories"])
    capacities = {
        f"{domain}:{category}": len(
            {row["image_sha256"] for row in candidates[(domain, category)]}
        )
        for domain in domains
        for category in categories
    }
    quotas = allocate_quotas(
        capacities,
        domains,
        categories,
        batch_size=int(protocol["selection"]["batch_size"]),
        baseline_per_cell=int(protocol["selection"]["baseline_records_per_cell"]),
        records_per_domain=int(protocol["selection"]["records_per_domain"]),
    )
    records, rejection_audit = select_with_quotas(
        candidates, exclusion, domains, categories, quotas
    )
    selected_hashes = {record["image_sha256"] for record in records}
    checks = {
        "source_unique_image_count": len(source_images)
        == int(protocol["acceptance"]["source_unique_image_count"]),
        "registry_unique_images_match": registry_unique_images == len(source_images),
        "combined_exclusion_count": len(exclusion)
        == int(protocol["acceptance"]["combined_exclusion_count"]),
        "selected_count": len(records) == int(protocol["acceptance"]["selected_count"]),
        "selected_unique_content": len(selected_hashes) == len(records),
        "selected_exclusion_overlap": not selected_hashes.intersection(exclusion),
        "all_quotas_batch_aligned": all(
            quota % int(protocol["selection"]["batch_size"]) == 0
            for quota in quotas.values()
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"W22S capacity acceptance failed: {checks}")

    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22S_SIXTH_IDENTITY_CAPACITY_AUDIT_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "boundary_hash_counts": {name: len(values) for name, values in boundaries.items()},
        "pairwise_boundary_overlap": pairwise,
        "combined_exclusion_count": len(exclusion),
        "candidate_unique_image_capacity": capacities,
        "derived_domain_category_quotas": quotas,
        "selected_count": len(records),
        "selected_identity_sha256": identity_digest(records),
        "candidate_audit": dict(sorted(candidate_audit.items())),
        "selection_rejection_audit": dict(sorted(rejection_audit.items())),
        "checks": checks,
        "policy_audit": {
            "model_modules_loaded": 0,
            "model_forwards": 0,
            "answer_text_loaded": False,
            "parameter_updates": 0,
            "old_calibration_forwards": 0,
            "old_confirmation_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
