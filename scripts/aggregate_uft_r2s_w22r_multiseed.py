#!/usr/bin/env python3
"""Aggregate the frozen W22R recipe across the existing and two replication seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def mean_std(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "values": [float(value) for value in array],
        "mean": float(array.mean()),
        "sample_std": float(array.std(ddof=1)),
    }


def main() -> None:
    args = parse_args()
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W22R aggregate protocol SHA-256 differs")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W22R_THREE_SEED_AGGREGATION_PREREGISTERED":
        raise ValueError("protocol does not authorize W22R aggregation")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W22R aggregate output differs from preregistration")
    if args.output.exists():
        raise FileExistsError("refusing to overwrite W22R aggregate")

    master_specification = protocol["master_protocol"]
    master_path = resolve_workspace_path(master_specification["path"])
    verify_file(master_path, master_specification["sha256"], "master protocol")
    master = json.loads(master_path.read_text())
    if master.get("status") != master_specification["required_status"]:
        raise ValueError("W22R aggregate master status differs")
    for relative, expected in protocol["implementation_sha256"].items():
        verify_file(CODE_ROOT / relative, expected, relative)

    results = {}
    for seed, specification in protocol["seed_results"].items():
        path = resolve_workspace_path(specification["path"])
        if sha256_file(path) != specification["sha256"]:
            raise ValueError(f"W22R seed result changed: {seed}")
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W22R seed result status differs: {seed}")
        results[seed] = payload

    training_results = {}
    for seed, specification in protocol["training_results"].items():
        path = resolve_workspace_path(specification["path"])
        if sha256_file(path) != specification["sha256"]:
            raise ValueError(f"W22O training result changed: {seed}")
        payload = json.loads(path.read_text())
        if payload.get("status") not in specification["allowed_statuses"]:
            raise ValueError(f"W22O training status differs: {seed}")
        training_results[seed] = payload

    rows = {}
    for seed, payload in results.items():
        validation = payload["validation"]
        rows[seed] = {
            "passed": bool(validation["passed"]),
            "overall_question_only": float(validation["gate_values"]["overall_question_only"]),
            "overall_wrong_image": float(validation["gate_values"]["overall_wrong_image"]),
            "detailed_verification_wrong_image": float(
                validation["gate_values"]["detailed_verification_wrong_image"]
            ),
            "visual_attribute_grounding_wrong_image": float(
                validation["gate_values"]["visual_attribute_grounding_wrong_image"]
            ),
            "mean_matched_loss": float(validation["overall"]["mean_matched_loss"]),
            "result_sha256": protocol["seed_results"][seed]["sha256"],
        }
    metric_names = (
        "overall_question_only",
        "overall_wrong_image",
        "detailed_verification_wrong_image",
        "visual_attribute_grounding_wrong_image",
        "mean_matched_loss",
    )
    aggregate = {
        name: mean_std([rows[seed][name] for seed in sorted(rows)]) for name in metric_names
    }
    gate = protocol["aggregate_acceptance"]
    expected_seeds = {str(seed) for seed in protocol["expected_residual_seeds"]}
    observed_seeds = set(rows)
    parent_unchanged = all(
        bool(payload["train_report"]["parent_potential_state_unchanged"])
        for payload in training_results.values()
    )
    finalizer_restore_exact = all(
        all(payload["engineering_checks"][name] for name in (
            "parameter_storage_unchanged",
            "parent_potential_values_restored_exactly",
            "adapter_values_restored_exactly",
        ))
        for seed, payload in results.items()
        if seed != "20260891"
    )
    checks = {
        "minimum_individual_full_gate_passes": sum(row["passed"] for row in rows.values())
        >= int(gate["minimum_individual_full_gate_passes"]),
        "minimum_mean_overall_wrong_image_loss_increase": aggregate["overall_wrong_image"]["mean"]
        >= float(gate["minimum_mean_overall_wrong_image_loss_increase"]),
        "minimum_mean_detailed_verification_wrong_image_loss_increase": aggregate[
            "detailed_verification_wrong_image"
        ]["mean"]
        >= float(gate["minimum_mean_detailed_verification_wrong_image_loss_increase"]),
        "minimum_mean_visual_attribute_grounding_wrong_image_loss_increase": aggregate[
            "visual_attribute_grounding_wrong_image"
        ]["mean"]
        >= float(gate["minimum_mean_visual_attribute_grounding_wrong_image_loss_increase"]),
        "maximum_mean_internal_matched_loss": aggregate["mean_matched_loss"]["mean"]
        <= float(gate["maximum_mean_internal_matched_loss"]),
        "all_values_finite": all(
            np.isfinite(value)
            for row in rows.values()
            for name, value in row.items()
            if name not in {"passed", "result_sha256"}
        ),
        "all_parent_potential_states_unchanged": parent_unchanged,
        "all_finalizer_states_restored_exactly": finalizer_restore_exact,
        "all_replication_checkpoints_use_distinct_residual_seeds": observed_seeds
        == expected_seeds,
    }
    passed = all(checks.values())
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22R_THREE_SEED_REPLICATION_PASSED" if passed else "W22R_THREE_SEED_REPLICATION_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "seeds": rows,
        "aggregate": aggregate,
        "training_evidence": {
            seed: {
                "status": payload["status"],
                "parent_potential_state_unchanged": payload["train_report"][
                    "parent_potential_state_unchanged"
                ],
                "optimizer_steps": payload["train_report"]["optimizer_steps"],
                "finite": payload["train_report"]["finite"],
                "result_sha256": protocol["training_results"][seed]["sha256"],
            }
            for seed, payload in training_results.items()
        },
        "checks": checks,
        "passed": passed,
        "claim_boundary": protocol["claim_boundary"],
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
