#!/usr/bin/env python3
"""Pair the frozen W25 result with its W24 v7 parent on Development."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_structured_calibration_v5 as training_v5
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W25_RICH_EXPERT_SUMMARY_DEVELOPMENT_PAIR_PREREGISTERED"
RESULT_STATUS = "W25_RICH_EXPERT_SUMMARY_DEVELOPMENT_PAIR_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W25 paired {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W25 paired protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W25 paired Development")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or boundary.get("selection_use") != "report_only"
    ):
        raise PermissionError("W25 paired protocol crossed its Development boundary")
    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W25 paired output differs from the registered path")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite W25 paired output: {expected_output}")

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
            raise ValueError(f"W25 paired implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    parent_protocol = json.loads(
        Path(audit["artifacts"]["v7_training_protocol"]["path"]).read_text()
    )
    if parent_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("W25 paired evaluation has the wrong v7 lineage")
    v1.validate_non_test_boundary(parent_protocol)
    candidate = json.loads(
        Path(audit["artifacts"]["w25_result"]["path"]).read_text()
    )
    if (
        candidate.get("status") != w25.RESULT_STATUS["development"]
        or candidate.get("mode") != "development"
        or not candidate.get("checks")
        or not all(candidate["checks"].values())
        or int(candidate.get("policy_audit", {}).get("formal_or_test_forwards", -1))
        != 0
    ):
        raise ValueError("W25 candidate is not a frozen passing Development result")
    checkpoint = candidate.get("checkpoint", {})
    registered_checkpoint = audit["artifacts"]["w25_checkpoint"]
    if (
        Path(checkpoint.get("path", "")).resolve()
        != Path(registered_checkpoint["path"]).resolve()
        or checkpoint.get("sha256") != registered_checkpoint["sha256"]
    ):
        raise ValueError("W25 candidate result and checkpoint differ")
    return protocol, audit, parent_protocol, candidate


def paired_token_f1(
    parent_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, dict[str, bool]]:
    if len(parent_rows) != len(candidate_rows) or not parent_rows:
        raise ValueError("paired rows must be matching and non-empty")
    identities_equal = all(
        parent["sample_id"] == candidate["sample_id"]
        for parent, candidate in zip(parent_rows, candidate_rows)
    )
    references_equal = all(
        parent["reference"] == candidate["reference"]
        for parent, candidate in zip(parent_rows, candidate_rows)
    )
    if not identities_equal or not references_equal:
        raise ValueError("parent and candidate rows are not strictly aligned")
    differences = np.asarray(
        [
            answer_token_f1(candidate["prediction"], candidate["reference"])
            - answer_token_f1(parent["prediction"], parent["reference"])
            for parent, candidate in zip(parent_rows, candidate_rows)
        ],
        dtype=np.float64,
    )
    return differences, {
        "sample_id_alignment": identities_equal,
        "reference_alignment": references_equal,
    }


def paired_bootstrap(
    differences: np.ndarray, *, seed: int, draws: int
) -> dict[str, float]:
    if differences.ndim != 1 or not len(differences) or draws <= 0:
        raise ValueError("paired bootstrap requires differences and positive draws")
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(differences), size=(draws, len(differences)))
    means = differences[indices].mean(axis=1)
    return {
        "mean_delta": float(differences.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "bootstrap_probability_positive": float(np.mean(means > 0)),
        "draws": int(draws),
        "seed": int(seed),
    }


def metric_summary(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {
        name: evaluation[name]
        for name in (
            "sample_count",
            "mean_language_loss",
            "token_f1",
            "exact_match",
            "nonempty_rate",
            "macro_dataset_task_token_f1",
            "dataset_task_token_f1",
            "routing",
        )
    }


def main() -> None:
    args = parse_args()
    protocol, audit, parent_protocol, candidate = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W25 paired evaluation requires CUDA")
    seed = int(protocol["execution"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    samples, metadata = training_v5.load_structured_training_data(
        parent_protocol, "development"
    )
    indices = w25.select_development_indices(
        samples["development"],
        metadata["development"],
        int(protocol["evaluation"]["samples_per_task"]),
    )
    selected_samples = [
        v1.PromptedDataset(samples["development"], [index])[0]
        for index in indices
    ]
    selected_metadata = [metadata["development"][index] for index in indices]
    candidate_rows = candidate["evaluation"]["predictions"]
    expected_ids = [sample.stage2.sample_id for sample in selected_samples]
    if [row["sample_id"] for row in candidate_rows] != expected_ids:
        raise ValueError("W25 candidate rows differ from the frozen paired subset")

    parent_audit = {
        "parents": {
            "v7_checkpoint": audit["artifacts"]["v7_checkpoint"],
            "v7_training_protocol": audit["artifacts"]["v7_training_protocol"],
        }
    }
    model, model_audit = w25.build_parent(
        {"data_boundary": {"formal_evaluation_authorized": False}},
        parent_audit,
        parent_protocol,
        device,
    )
    before = w25.parent_parameter_versions(model)
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            parent_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    parent = v1.evaluate_model(
        model,
        selected_samples,
        selected_metadata,
        vocabulary,
        device,
        batch_size=int(protocol["evaluation"]["batch_size"]),
        max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]),
    )
    parent_unchanged = w25.parent_parameter_versions(model) == before
    differences, alignment = paired_token_f1(
        parent["predictions"], candidate_rows
    )
    bootstrap = paired_bootstrap(
        differences,
        seed=seed,
        draws=int(protocol["evaluation"]["bootstrap_draws"]),
    )
    candidate_metrics = metric_summary(candidate["evaluation"])
    parent_metrics = metric_summary(parent)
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
    checks = {
        **alignment,
        "candidate_sample_count": len(candidate_rows)
        == int(protocol["evaluation"]["sample_count"]),
        "parent_sample_count": len(parent["predictions"])
        == int(protocol["evaluation"]["sample_count"]),
        "candidate_metric_recomputed": bool(
            np.isclose(
                candidate_metrics["token_f1"],
                np.mean(
                    [
                        answer_token_f1(row["prediction"], row["reference"])
                        for row in candidate_rows
                    ]
                ),
                atol=1e-12,
            )
        ),
        "parent_nonempty": parent_metrics["nonempty_rate"] == 1.0,
        "parent_parameters_unchanged": parent_unchanged,
        "formal_or_test_forwards_zero": True,
    }
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS if all(checks.values()) else "W25_PAIR_GATES_FAILED",
        "artifact_audit": audit,
        "model_audit": model_audit,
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
                parent["predictions"], candidate_rows, differences
            )
        ],
        "checks": checks,
        "policy_audit": {
            "development_parent_forwards": len(parent["predictions"]),
            "candidate_forwards_reused_from_frozen_result": len(candidate_rows),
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
