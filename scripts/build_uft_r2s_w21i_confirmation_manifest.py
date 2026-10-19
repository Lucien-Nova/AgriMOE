#!/usr/bin/env python3
"""Freeze a model-blind, content-disjoint confirmation identity set."""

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


PROTOCOL_TO_MANIFEST_STATUS = {
    "W21I_FOURTH_CONFIRMATION_IDENTITY_BUILD_PREREGISTERED": (
        "W21I_FOURTH_CONFIRMATION_IDENTITIES_FROZEN"
    ),
    "W21J_FIFTH_CONFIRMATION_IDENTITY_BUILD_PREREGISTERED": (
        "W21J_FIFTH_CONFIRMATION_IDENTITIES_FROZEN"
    ),
    "W22S_SIXTH_CONFIRMATION_IDENTITY_BUILD_PREREGISTERED": (
        "W22S_SIXTH_CONFIRMATION_IDENTITIES_FROZEN"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") not in PROTOCOL_TO_MANIFEST_STATUS:
        raise ValueError("protocol does not authorize a W21 identity construction")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W21I output differs from preregistration")
    exclusion_output = resolve_workspace_path(protocol["exclusion_output"])
    if args.output.exists() or exclusion_output.exists():
        raise FileExistsError("W21I output already exists")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W21I parent {name} status differs")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        path = resolve_workspace_path(specification["path"])
        if name == "plant_root":
            if not path.is_dir():
                raise FileNotFoundError(path)
            runtime_inputs[name] = {"path": str(path.resolve()), "is_directory": True}
        else:
            runtime_inputs[name] = verify_file(path, specification["sha256"], name)
    implementation = {
        relative: verify_file(CODE_ROOT / relative, expected, relative)
        for relative, expected in protocol["implementation_sha256"].items()
    }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def manifest_hashes(protocol: dict[str, Any], parent_name: str) -> set[str]:
    path = resolve_workspace_path(protocol["parents"][parent_name]["path"])
    payload = json.loads(path.read_text())
    return {record["image_sha256"] for record in payload["records"]}


def identity_digest(records: list[dict[str, Any]]) -> str:
    """Hash the ordered answer-blind fields frozen by the capacity audit."""

    identity = [
        [
            record["question_id"],
            record["image_sha256"],
            record["domain"],
            record["question_category"],
        ]
        for record in records
    ]
    encoded = json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_capacity_adjusted_records(
    protocol: dict[str, Any],
    candidates: dict[tuple[str, str], list[dict[str, Any]]],
    exclusion_hashes: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Apply only the answer-blind quota map frozen by the capacity audit."""

    quotas = protocol["selection"]["domain_category_quotas"]
    used_image_ids: set[str] = set()
    used_image_hashes: set[str] = set()
    selected = []
    audit: Counter[str] = Counter()
    for domain in protocol["selection"]["domains"]:
        for category in protocol["selection"]["question_categories"]:
            key = f"{domain}:{category}"
            quota = int(quotas[key])
            accepted = 0
            for candidate in candidates[(domain, category)]:
                if candidate["image_id"] in used_image_ids:
                    audit["rejected_selected_image_id_reuse"] += 1
                    continue
                if candidate["image_sha256"] in used_image_hashes:
                    audit["rejected_selected_content_reuse"] += 1
                    continue
                if candidate["image_sha256"] in exclusion_hashes:
                    raise ValueError("consumed content survived W22S candidate filtering")
                image_path = Path(candidate["image_path"])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                if sha256_file(image_path) != candidate["image_sha256"]:
                    raise ValueError(f"W22S selected raw image changed: {image_path}")
                selected.append(candidate)
                used_image_ids.add(candidate["image_id"])
                used_image_hashes.add(candidate["image_sha256"])
                accepted += 1
                if accepted == quota:
                    break
            if accepted != quota:
                raise ValueError(f"W22S capacity-adjusted quota is infeasible: {key}")
    return selected, audit


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    inputs = protocol["runtime_inputs"]
    parquet_path = resolve_workspace_path(inputs["plant_train_parquet"]["path"])
    plant_root = resolve_workspace_path(inputs["plant_root"]["path"])
    registry_path = resolve_workspace_path(inputs["formal_registry"]["path"])
    vocabulary = ConceptVocabulary.load(resolve_workspace_path(inputs["concept_vocabulary"]["path"]))

    manifest_parents = protocol["exclusion"].get(
        "manifest_parents",
        {
            "w19a5": "consumed_w19a5_manifest",
            "w19a8": "consumed_w19a8_manifest",
            "w19a10": "consumed_w19a10_manifest",
        },
    )
    boundaries = {
        "base": set(
            resolve_workspace_path(inputs["base_exclusion"]["path"])
            .read_text()
            .splitlines()
        ),
        **{
            name: manifest_hashes(protocol, parent_name)
            for name, parent_name in manifest_parents.items()
        },
    }
    pairwise_overlap = {}
    names = list(boundaries)
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            key = f"{names[left]}:{names[right]}"
            pairwise_overlap[key] = len(boundaries[names[left]].intersection(boundaries[names[right]]))
    if any(pairwise_overlap.values()):
        raise ValueError(f"W21I exclusion boundaries overlap: {pairwise_overlap}")
    combined_exclusion = set().union(*boundaries.values())
    if len(combined_exclusion) != int(protocol["exclusion"]["combined_hash_count"]):
        raise ValueError("W21I combined exclusion count differs")

    prefiltered, source_images = selection.load_image_prefilter(
        parquet_path,
        int(protocol["seed"]),
        int(protocol["selection"]["prefilter_image_count"]),
    )
    registry, registry_unique_images = selection.load_formal_registry(registry_path)
    candidates, candidate_audit = selection.collect_candidates(
        protocol,
        parquet_path,
        plant_root,
        prefiltered,
        registry,
        combined_exclusion,
        vocabulary,
    )
    # Preserve all historical protocols while enabling only the explicitly frozen map.
    quota_map = protocol["selection"].get("domain_category_quotas")
    if quota_map is None:
        records, selection_rejections = selection.select_records(
            protocol, candidates, combined_exclusion
        )
    else:
        records, selection_rejections = select_capacity_adjusted_records(
            protocol, candidates, combined_exclusion
        )

    domain_category_counts = Counter(
        f"{record['domain']}:{record['question_category']}" for record in records
    )
    image_ids = {record["image_id"] for record in records}
    image_hashes = {record["image_sha256"] for record in records}
    selected_identity_sha256 = identity_digest(records)
    expected = protocol["acceptance"]
    checks = {
        "source_unique_image_count": len(source_images) == int(expected["source_unique_image_count"]),
        "registry_unique_image_count_matches_source": registry_unique_images == len(source_images),
        "prefilter_image_count": len(prefiltered) == int(expected["prefilter_image_count"]),
        "combined_exclusion_hash_count": len(combined_exclusion) == int(expected["combined_exclusion_hash_count"]),
        "selected_count": len(records) == int(expected["selected_count"]),
        "domain_category_cell_count": len(domain_category_counts) == int(expected["domain_category_cell_count"]),
        "domain_category_counts": (
            all(
                count == int(expected["each_domain_category_count"])
                for count in domain_category_counts.values()
            )
            if quota_map is None
            else dict(sorted(domain_category_counts.items()))
            == {key: int(value) for key, value in sorted(quota_map.items())}
        ),
        "selected_identity_sha256": (
            selected_identity_sha256
            == str(protocol["selection"].get("expected_identity_sha256"))
            if quota_map is not None
            else True
        ),
        "unique_image_id_count": len(image_ids) == int(expected["unique_image_id_count"]),
        "unique_image_sha256_count": len(image_hashes) == int(expected["unique_image_sha256_count"]),
        "selected_combined_exclusion_overlap": not image_hashes.intersection(combined_exclusion),
        "answer_text_loaded": int(expected["answer_text_loaded"]) == 0,
        "model_forwards": int(expected["model_forwards"]) == 0,
        "parameter_updates": int(expected["parameter_updates"]) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W21I identity acceptance failed: {checks}")

    exclusion_output = resolve_workspace_path(protocol["exclusion_output"])
    exclusion_output.parent.mkdir(parents=True, exist_ok=True)
    exclusion_output.write_text("\n".join(sorted(combined_exclusion)) + "\n")
    manifest = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": PROTOCOL_TO_MANIFEST_STATUS[protocol["status"]],
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection": {
            "seed": int(protocol["seed"]),
            "source_unique_image_count": len(source_images),
            "registry_unique_image_count": registry_unique_images,
            "prefilter_image_count": len(prefiltered),
            "boundary_hash_counts": {name: len(values) for name, values in boundaries.items()},
            "pairwise_overlap": pairwise_overlap,
            "combined_exclusion_hash_count": len(combined_exclusion),
            "combined_exclusion_path": str(exclusion_output.resolve()),
            "combined_exclusion_sha256": sha256_file(exclusion_output),
            "selected_count": len(records),
            "selected_identity_sha256": selected_identity_sha256,
            "domain_category_counts": dict(sorted(domain_category_counts.items())),
            "unique_image_id_count": len(image_ids),
            "unique_image_sha256_count": len(image_hashes),
            "candidate_audit": dict(sorted(candidate_audit.items())),
            "selection_rejection_audit": dict(sorted(selection_rejections.items())),
            "selection_uses_model_outputs": False,
            "answer_text_loaded": False,
        },
        "engineering_checks": checks,
        "records": records,
        "policy_audit": {
            "model_modules_loaded": 0,
            "model_forwards": 0,
            "parameter_updates": 0,
            "answer_text_loaded": False,
            "calibration_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "confirmation_consumed": False,
        },
    }
    atomic_write_json(args.output, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "status": manifest["status"],
                **manifest["selection"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
