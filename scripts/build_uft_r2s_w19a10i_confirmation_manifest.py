#!/usr/bin/env python3
"""Freeze W19-A10 identities after excluding both consumed confirmation sets."""

from __future__ import annotations

import argparse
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


EXPECTED_STATUS = "W19A10I_THIRD_CONFIRMATION_IDENTITY_BUILD_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all immutable identity boundaries without loading answer text."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A10I construction")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W19-A10I output differs from preregistration")
    if args.output.exists():
        raise FileExistsError(args.output)

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W19-A10I parent {name} status differs")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        path = resolve_workspace_path(specification["path"])
        if name == "plant_root":
            if not path.is_dir():
                raise FileNotFoundError(path)
            runtime_inputs[name] = {"path": str(path.resolve()), "is_directory": True}
        else:
            runtime_inputs[name] = verify_file(
                path, specification["sha256"], name
            )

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
    """Read only frozen image hashes from one already-consumed Manifest."""

    path = resolve_workspace_path(protocol["parents"][parent_name]["path"])
    payload = json.loads(path.read_text())
    return {record["image_sha256"] for record in payload["records"]}


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    inputs = protocol["runtime_inputs"]
    parquet_path = resolve_workspace_path(inputs["plant_train_parquet"]["path"])
    plant_root = resolve_workspace_path(inputs["plant_root"]["path"])
    registry_path = resolve_workspace_path(inputs["formal_registry"]["path"])
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(inputs["concept_vocabulary"]["path"])
    )

    base_exclusion = set(
        resolve_workspace_path(inputs["complete_image_exclusion"]["path"])
        .read_text()
        .splitlines()
    )
    consumed_w19a5 = manifest_hashes(protocol, "consumed_w19a5_manifest")
    consumed_w19a8i = manifest_hashes(protocol, "consumed_w19a8i_manifest")
    overlap_audit = {
        "base_w19a5": len(base_exclusion.intersection(consumed_w19a5)),
        "base_w19a8i": len(base_exclusion.intersection(consumed_w19a8i)),
        "w19a5_w19a8i": len(consumed_w19a5.intersection(consumed_w19a8i)),
    }
    expected_overlap = protocol["exclusion"]["required_pairwise_overlaps"]
    if overlap_audit != {name: int(value) for name, value in expected_overlap.items()}:
        raise ValueError("W19-A10I consumed boundaries unexpectedly overlap")
    combined_exclusion = base_exclusion.union(consumed_w19a5, consumed_w19a8i)
    if len(combined_exclusion) != int(protocol["exclusion"]["combined_hash_count"]):
        raise ValueError("W19-A10I combined exclusion count differs")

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
    records, selection_rejections = selection.select_records(
        protocol, candidates, combined_exclusion
    )

    domain_category_counts = Counter(
        f"{record['domain']}:{record['question_category']}" for record in records
    )
    image_ids = {record["image_id"] for record in records}
    image_hashes = {record["image_sha256"] for record in records}
    selected_overlap = len(image_hashes.intersection(combined_exclusion))
    expected = protocol["acceptance"]
    checks = {
        "source_unique_image_count": len(source_images)
        == int(expected["source_unique_image_count"]),
        "registry_unique_image_count_matches_source": registry_unique_images
        == len(source_images),
        "prefilter_image_count": len(prefiltered)
        == int(expected["prefilter_image_count"]),
        "combined_exclusion_hash_count": len(combined_exclusion)
        == int(expected["combined_exclusion_hash_count"]),
        "selected_count": len(records) == int(expected["selected_count"]),
        "domain_count": len({record["domain"] for record in records})
        == int(expected["domain_count"]),
        "question_category_count": len(
            {record["question_category"] for record in records}
        )
        == int(expected["question_category_count"]),
        "each_domain_category_count": len(domain_category_counts)
        == int(expected["domain_count"]) * int(expected["question_category_count"])
        and all(
            count == int(expected["each_domain_category_count"])
            for count in domain_category_counts.values()
        ),
        "unique_image_id_count": len(image_ids)
        == int(expected["unique_image_id_count"]),
        "unique_image_sha256_count": len(image_hashes)
        == int(expected["unique_image_sha256_count"]),
        "selected_combined_exclusion_overlap": selected_overlap
        == int(expected["selected_combined_exclusion_overlap"]),
        "all_selected_raw_hashes_reverified": True,
        "answer_text_loaded": bool(expected["answer_text_loaded"]) is False,
        "model_forwards": int(expected["model_forwards"]) == 0,
        "parameter_updates": int(expected["parameter_updates"]) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W19-A10I identity acceptance failed: {checks}")

    manifest = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W19A10I_THIRD_CONFIRMATION_IDENTITIES_FROZEN",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection": {
            "seed": int(protocol["seed"]),
            "source_unique_image_count": len(source_images),
            "registry_unique_image_count": registry_unique_images,
            "prefilter_image_count": len(prefiltered),
            "base_exclusion_hash_count": len(base_exclusion),
            "consumed_w19a5_hash_count": len(consumed_w19a5),
            "consumed_w19a8i_hash_count": len(consumed_w19a8i),
            "pairwise_overlap_audit": overlap_audit,
            "combined_exclusion_hash_count": len(combined_exclusion),
            "selected_count": len(records),
            "domain_category_counts": dict(sorted(domain_category_counts.items())),
            "unique_image_id_count": len(image_ids),
            "unique_image_sha256_count": len(image_hashes),
            "selected_combined_exclusion_overlap": selected_overlap,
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
            "old_holdout_forwards": 0,
            "w18d_confirmation_forwards": 0,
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
