#!/usr/bin/env python3
"""Freeze Train-only structured-answer candidates and Development coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from agrimoe.data import VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import parse_prediction
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_structured_calibration_v5 as training_v5

EXPECTED_STATUS = "W24_V7_TRAIN_ONLY_CANDIDATE_AUDIT_PREREGISTERED"
EXPECTED_RESULT_STATUS = "W24_V7_TRAIN_ONLY_CANDIDATE_AUDIT_COMPLETED"
TARGET_MODES = ("numeric", "numeric_range", "short")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def same_artifact_identity(
    left: dict[str, Any], right: dict[str, Any]
) -> bool:
    """Compare immutable artifact identity while ignoring descriptive metadata."""

    return all(left.get(field) == right.get(field) for field in ("path", "sha256"))


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v7 candidate-audit protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v7 candidate audit")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["train", "development"]
        or boundary.get("candidate_construction_partition") != "train"
        or boundary.get("development_usage") != "coverage_audit_only"
        or boundary.get("test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
    ):
        raise ValueError("v7 candidate audit has an invalid split/update boundary")
    if tuple(protocol["audit"]["target_answer_modes"]) != TARGET_MODES:
        raise ValueError("v7 candidate audit changed its target answer modes")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v7 candidate-audit output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v7 candidate audit: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "training_inputs": {},
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = _verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v7 candidate-audit implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    training_protocol = json.loads(
        Path(audit["shared_artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != training_v5.EXPECTED_STATUS:
        raise ValueError("v7 candidate audit has the wrong v5 training protocol")
    v1.validate_non_test_boundary(training_protocol)
    audit["training_inputs"] = {
        name: _verify(specification, f"training_input.{name}")
        for name, specification in training_protocol["training_inputs"].items()
    }
    if not same_artifact_identity(
        training_protocol["training_inputs"]["resolved_records_index"],
        protocol["shared_artifacts"]["resolved_records_index"],
    ):
        raise ValueError("v7 candidate audit changed the resolved Train/Development index")
    return protocol, audit, training_protocol


def canonical_answer(answer: str, answer_mode: str) -> str:
    if answer_mode not in TARGET_MODES:
        raise ValueError(f"candidate audit does not support answer mode: {answer_mode}")
    canonical = parse_prediction(str(answer), answer_mode=answer_mode)
    if not canonical:
        raise ValueError(f"empty canonical {answer_mode} reference")
    return canonical


def _group_key(item: dict[str, Any]) -> tuple[str, int, str]:
    return str(item["dataset"]), int(item["task_id"]), str(item["answer_mode"])


def audit_candidate_spaces(
    samples: dict[str, Sequence[VisionLanguageSample]],
    metadata: dict[str, Sequence[dict[str, Any]]],
    *,
    maximum_candidates: int,
    minimum_development_coverage: float,
) -> dict[str, Any]:
    if set(samples) != {"train", "development"} or set(metadata) != set(samples):
        raise ValueError("candidate audit requires exactly Train and Development")
    if maximum_candidates <= 0 or not 0.0 <= minimum_development_coverage <= 1.0:
        raise ValueError("candidate audit thresholds are invalid")
    for partition in samples:
        if len(samples[partition]) != len(metadata[partition]):
            raise ValueError(f"{partition} samples and metadata are misaligned")

    sample_ids = {
        partition: {sample.stage2.sample_id for sample in selected}
        for partition, selected in samples.items()
    }
    overlap = sample_ids["train"] & sample_ids["development"]
    if overlap:
        raise ValueError("Train and Development sample IDs overlap")

    grouped: dict[str, dict[tuple[str, int, str], Counter[str]]] = {
        "train": defaultdict(Counter),
        "development": defaultdict(Counter),
    }
    mode_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "development": Counter(),
    }
    for partition in ("train", "development"):
        for sample, item in zip(samples[partition], metadata[partition]):
            mode = str(item["answer_mode"])
            if mode not in TARGET_MODES:
                continue
            grouped[partition][_group_key(item)][canonical_answer(sample.answer, mode)] += 1
            mode_counts[partition][mode] += 1

    groups = []
    total_development = 0
    total_covered = 0
    for key in sorted(set(grouped["train"]) | set(grouped["development"])):
        dataset, task_id, answer_mode = key
        train_counts = grouped["train"].get(key, Counter())
        development_counts = grouped["development"].get(key, Counter())
        candidates = sorted(train_counts)
        covered = sum(
            count for answer, count in development_counts.items() if answer in train_counts
        )
        development_count = sum(development_counts.values())
        coverage = covered / development_count if development_count else 1.0
        missing = [
            {
                "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                "count": count,
            }
            for answer, count in sorted(development_counts.items())
            if answer not in train_counts
        ]
        eligible = (
            development_count > 0
            and 0 < len(candidates) <= maximum_candidates
            and coverage >= minimum_development_coverage
        )
        groups.append(
            {
                "key": f"{dataset}::{task_id}::{answer_mode}",
                "dataset": dataset,
                "task_id": task_id,
                "answer_mode": answer_mode,
                "train_sample_count": sum(train_counts.values()),
                "train_candidate_count": len(candidates),
                "train_candidates": [
                    {"answer": answer, "count": train_counts[answer]}
                    for answer in candidates
                ],
                "development_sample_count": development_count,
                "development_distinct_reference_count": len(development_counts),
                "development_covered_count": covered,
                "development_coverage": coverage,
                "development_missing_reference_hashes": missing,
                "eligible_for_candidate_decoding": eligible,
            }
        )
        total_development += development_count
        total_covered += covered

    return {
        "split_audit": {
            "train_sample_id_count": len(sample_ids["train"]),
            "development_sample_id_count": len(sample_ids["development"]),
            "sample_id_overlap_count": 0,
            "candidate_construction_partition": "train",
            "development_usage": "coverage_audit_only",
        },
        "answer_mode_counts": {
            partition: dict(sorted(counts.items()))
            for partition, counts in mode_counts.items()
        },
        "summary": {
            "group_count": len(groups),
            "eligible_group_count": sum(
                int(group["eligible_for_candidate_decoding"]) for group in groups
            ),
            "development_target_sample_count": total_development,
            "development_covered_count": total_covered,
            "development_coverage": (
                total_covered / total_development if total_development else 1.0
            ),
        },
        "groups": groups,
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol = load_protocol(args)
    samples, metadata = training_v5.load_structured_training_data(
        training_protocol, mode="development"
    )
    candidate_audit = audit_candidate_spaces(
        samples,
        metadata,
        maximum_candidates=int(protocol["audit"]["maximum_candidates_per_group"]),
        minimum_development_coverage=float(
            protocol["audit"]["minimum_development_coverage"]
        ),
    )
    report = {
        "format_version": 1,
        "scope": "W24 Train-only structured-answer candidate manifest and Development coverage",
        "status": EXPECTED_RESULT_STATUS,
        "audit_passed": True,
        "artifact_audit": audit,
        "candidate_audit": candidate_audit,
        "policy_audit": {
            "candidate_construction_partition": "train",
            "development_usage": "coverage_audit_only",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "formal_evaluation_authorized": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "audit_passed": report["audit_passed"],
                "summary": candidate_audit["summary"],
                "answer_mode_counts": candidate_audit["answer_mode_counts"],
                "eligible_groups": [
                    group["key"]
                    for group in candidate_audit["groups"]
                    if group["eligible_for_candidate_decoding"]
                ],
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
