#!/usr/bin/env python3
"""Pair frozen W26 rows with frozen W24 v7 rows without a new forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts import evaluate_uft_r2s_w25_development_pair as w25_pair
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w26_direct_expert_residual as w26

EXPECTED_STATUS = "W26_DEVELOPMENT_PAIR_OFFLINE_PREREGISTERED"
RESULT_STATUS = "W26_DEVELOPMENT_PAIR_OFFLINE_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W26 offline paired {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or boundary.get("selection_use") != "report_only"
    ):
        raise PermissionError("W26 offline pair crossed its zero-forward boundary")


def parent_rows(pair_result: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "dataset": row["dataset"],
            "task_id": row["task_id"],
            "reference": row["reference"],
            "prediction": row["parent_prediction"],
        }
        for row in pair_result["paired_rows"]
    ]


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W26 offline paired protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W26 offline paired Development")
    validate_boundary(protocol)
    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W26 offline paired output differs from protocol")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite W26 paired output: {expected_output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
        "implementation": {},
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"W26 offline paired implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    candidate = json.loads(
        Path(audit["artifacts"]["w26_result"]["path"]).read_text()
    )
    if (
        candidate.get("status") != w26.RESULT_STATUS["development"]
        or candidate.get("mode") != "development"
        or not candidate.get("checks")
        or not all(candidate["checks"].values())
        or int(candidate.get("policy_audit", {}).get("formal_or_test_forwards", -1))
        != 0
    ):
        raise ValueError("W26 candidate is not a passing non-Test result")
    checkpoint = candidate.get("checkpoint", {})
    registered_checkpoint = audit["artifacts"]["w26_checkpoint"]
    if (
        Path(checkpoint.get("path", "")).resolve()
        != Path(registered_checkpoint["path"]).resolve()
        or checkpoint.get("sha256") != registered_checkpoint["sha256"]
    ):
        raise ValueError("W26 result and checkpoint differ")

    frozen_pair = json.loads(
        Path(audit["artifacts"]["w25_pair_result"]["path"]).read_text()
    )
    pair_policy = frozen_pair.get("policy_audit", {})
    if (
        frozen_pair.get("status") != w25_pair.RESULT_STATUS
        or not frozen_pair.get("checks")
        or not all(frozen_pair["checks"].values())
        or int(pair_policy.get("formal_or_test_forwards", -1)) != 0
        or int(pair_policy.get("parameter_updates", -1)) != 0
    ):
        raise ValueError("frozen W25 parent pair is not valid non-Test evidence")
    return protocol, audit, candidate, frozen_pair


def main() -> None:
    args = parse_args()
    protocol, audit, candidate, frozen_pair = load_protocol(args)
    parent = parent_rows(frozen_pair)
    candidate_rows = candidate["evaluation"]["predictions"]
    differences, alignment = w25_pair.paired_token_f1(parent, candidate_rows)
    bootstrap = w25_pair.paired_bootstrap(
        differences,
        seed=int(protocol["execution"]["seed"]),
        draws=int(protocol["evaluation"]["bootstrap_draws"]),
    )
    parent_metrics = frozen_pair["parent"]
    candidate_metrics = w25_pair.metric_summary(candidate["evaluation"])
    bucket_delta = {
        key: float(candidate_metrics["dataset_task_token_f1"][key])
        - float(parent_metrics["dataset_task_token_f1"][key])
        for key in parent_metrics["dataset_task_token_f1"]
    }
    deltas = {
        "mean_language_loss_candidate_minus_parent": float(
            candidate_metrics["mean_language_loss"]
            - parent_metrics["mean_language_loss"]
        ),
        "token_f1_candidate_minus_parent": float(
            candidate_metrics["token_f1"] - parent_metrics["token_f1"]
        ),
        "exact_match_candidate_minus_parent": float(
            candidate_metrics["exact_match"] - parent_metrics["exact_match"]
        ),
        "macro_dataset_task_token_f1_candidate_minus_parent": float(
            candidate_metrics["macro_dataset_task_token_f1"]
            - parent_metrics["macro_dataset_task_token_f1"]
        ),
        "dataset_task_token_f1_candidate_minus_parent": bucket_delta,
    }
    parent_recomputed = float(
        np.mean(
            [answer_token_f1(row["prediction"], row["reference"]) for row in parent]
        )
    )
    candidate_recomputed = float(
        np.mean(
            [
                answer_token_f1(row["prediction"], row["reference"])
                for row in candidate_rows
            ]
        )
    )
    expected_count = int(protocol["evaluation"]["sample_count"])
    checks = {
        **alignment,
        "sample_count_exact": len(parent) == len(candidate_rows) == expected_count,
        "parent_metric_recomputed": bool(
            np.isclose(parent_metrics["token_f1"], parent_recomputed, atol=1e-12)
        ),
        "candidate_metric_recomputed": bool(
            np.isclose(
                candidate_metrics["token_f1"], candidate_recomputed, atol=1e-12
            )
        ),
        "development_forwards_zero": True,
        "formal_or_test_forwards_zero": True,
        "parameter_updates_zero": True,
    }
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS if all(checks.values()) else "W26_PAIR_GATES_FAILED",
        "artifact_audit": audit,
        "parent": parent_metrics,
        "candidate": candidate_metrics,
        "deltas": deltas,
        "paired_token_f1_bootstrap": bootstrap,
        "paired_rows": [
            {
                "sample_id": parent_row["sample_id"],
                "dataset": parent_row["dataset"],
                "task_id": parent_row["task_id"],
                "reference": parent_row["reference"],
                "parent_prediction": parent_row["prediction"],
                "candidate_prediction": candidate_row["prediction"],
                "token_f1_delta": float(delta),
            }
            for parent_row, candidate_row, delta in zip(
                parent, candidate_rows, differences
            )
        ],
        "checks": checks,
        "policy_audit": {
            "development_parent_forwards_reused": len(parent),
            "development_candidate_forwards_reused": len(candidate_rows),
            "new_development_forwards": 0,
            "parameter_updates": 0,
            "formal_or_test_forwards": 0,
            "selection_use": "report_only",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "deltas": deltas,
                "paired_token_f1_bootstrap": bootstrap,
                "checks": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
