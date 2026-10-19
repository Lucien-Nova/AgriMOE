#!/usr/bin/env python3
"""Audit the authoritative W24 formal manifests and claim boundaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.audit_formal_answer_protocol import audit_manifest
from scripts.train_uft_r2s_w24_progressive_unfreeze import resolve_workspace_path

EXPECTED_STATUS = "W24_ZERO_SHOT_BOUNDARY_OVERLAP_REPAIRED_PENDING_DEVELOPMENT_AND_FORMAL_FREEZE"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--registry-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _manifest(specification: dict[str, Any]) -> dict[str, Any]:
    path = resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"formal manifest SHA-256 mismatch: {path}")
    audit = audit_manifest(path, observed)
    if len(audit["reference_parse_failures"]) or len(audit["prompt_contract_failures"]):
        raise ValueError(f"formal prompt/scorer contract failed: {path}")
    if audit["sample_count"] != int(specification["sample_count"]):
        raise ValueError(f"formal manifest sample count mismatch: {path}")
    return audit


def audit_registry(path: Path, expected_sha256: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError("W24 boundary registry SHA-256 mismatch")
    registry = json.loads(path.read_text())
    if registry.get("status") != EXPECTED_STATUS:
        raise ValueError("W24 boundary registry is not the overlap-repaired revision")
    parent_spec = registry["parent_registry"]
    parent_path = resolve_workspace_path(parent_spec["path"])
    if sha256_file(parent_path) != parent_spec["sha256"]:
        raise ValueError("W24 parent boundary registry SHA-256 mismatch")
    parent = json.loads(parent_path.read_text())

    benchmarks = parent["benchmark_boundaries"]
    manifests = {
        "cddm": _manifest(benchmarks["CDDM"]["retained_manifest"]),
        "plantexpertvqa": _manifest(
            benchmarks["PlantExpertVQA"]["retained_manifest"]
        ),
        "earthvqa_val": _manifest(
            benchmarks["EarthVQA"]["current_retained_manifest"]
        ),
        "agmmu": _manifest(
            registry["replacement_formal_candidates"]["AgMMU"]["manifest"]
        ),
    }
    for subset, specification in sorted(
        registry["replacement_formal_candidates"]["AgroMind"]["manifests"].items()
    ):
        manifests[f"agromind_{subset.lower()}"] = _manifest(specification)
    expected_keys = {
        "cddm",
        "plantexpertvqa",
        "earthvqa_val",
        "agmmu",
        "agromind_as",
        "agromind_co",
        "agromind_gsr",
        "agromind_oc",
        "agromind_pdd",
        "agromind_pl",
        "agromind_vpr",
    }
    if set(manifests) != expected_keys:
        raise ValueError("W24 formal manifest set is incomplete")
    training = registry["training_boundary_unchanged"]
    if training["formal_test_forwards"] != 0:
        raise ValueError("W24 boundary registry already consumed formal forwards")
    if training["agmmu_training_membership"] or training["agromind_training_membership"]:
        raise ValueError("W24 dataset-held-out membership contract changed")
    earth = benchmarks["EarthVQA"]
    if (
        earth["official_test_status"] != "LOCAL_OFFICIAL_TEST_LEVEL_D_UNSCORABLE"
        or earth["official_test_local_answer_audit"]["nonempty_answer_count"] != 0
    ):
        raise ValueError("EarthVQA official Test scoring restriction changed")
    return {
        "format_version": 1,
        "scope": "W24 authoritative formal manifest, prompt, scorer, and claim-boundary audit",
        "status": "W24_FORMAL_CONTRACT_AUDIT_PASSED",
        "registry": {"path": str(path.resolve()), "sha256": observed},
        "parent_registry": {
            "path": str(parent_path.resolve()),
            "sha256": parent_spec["sha256"],
        },
        "training_boundary": {
            "training_datasets": training["training_datasets"],
            "supervised_held_out": ["CDDM", "PlantExpertVQA", "EarthVQA"],
            "dataset_held_out_after_overlap_exclusion": ["AgMMU", "AgroMind"],
            "allowed_zero_shot_wording": registry["claim_policy"]["eventual_allowed_wording"],
            "forbidden_zero_shot_wording": registry["claim_policy"]["forbidden_wording"],
        },
        "earthvqa_official_test": {
            "status": earth["official_test_status"],
            "qa_count": earth["official_test_local_answer_audit"]["qa_count"],
            "nonempty_answer_count": 0,
            "local_accuracy_forbidden": True,
            "future_use": "separately frozen one-time submission predictions only",
        },
        "manifests": manifests,
        "checks": {
            "all_manifest_shas_match": True,
            "all_sample_counts_match": True,
            "all_prompt_contracts_pass": True,
            "all_reference_parsers_pass": True,
            "replacement_overlap_intersection_zero": (
                registry["audited_overlap_boundary"]["remaining_flagged_image_sha_intersection"]
                == 0
            ),
            "formal_forwards_before_audit_zero": True,
            "earthvqa_test_local_scoring_forbidden": True,
        },
        "policy_audit": {"model_forwards": 0, "formal_test_forwards": 0},
    }


def main() -> None:
    args = parse_args()
    report = audit_registry(args.registry.resolve(), args.registry_sha256)
    if not all(report["checks"].values()):
        raise ValueError("W24 formal contract audit failed")
    atomic_write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "manifests"}, indent=2))


if __name__ == "__main__":
    main()
