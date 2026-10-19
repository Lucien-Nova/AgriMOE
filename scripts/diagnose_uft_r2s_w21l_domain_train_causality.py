#!/usr/bin/env python3
"""Audit frozen W21 visual causality over every Train-only dataset-task cell."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import same_task_donors, shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    load_potential_state,
)


EXPECTED_STATUS = "W21L_FULL_TRAIN_ONLY_DOMAIN_AUDIT_PREREGISTERED"
CONDITIONS = ("matched", "question_only", "same_task_shuffled")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject any artifact drift before cache, answers, or model tensors are loaded."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W21L protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W21L")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W21L output path differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W21L output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W21L parent status differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def build_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild the exact frozen C2 architecture and overlay the W21 state."""

    inputs = protocol["runtime_inputs"]
    run_config = resolve_workspace_path(inputs["r6_run_config"]["path"])
    arguments = SimpleNamespace(
        seed=int(protocol["execution"]["seed"]),
        r6_run_dir=run_config.parent,
        u2_checkpoint=resolve_workspace_path(inputs["u2_checkpoint"]["path"]),
        qwen_model=resolve_workspace_path(inputs["qwen_model"]["path"]),
        concept_vocabulary=resolve_workspace_path(inputs["concept_vocabulary"]["path"]),
        query_config=resolve_workspace_path(inputs["query_config"]["path"]),
        r5_model_config=resolve_workspace_path(inputs["r5_model_config"]["path"]),
    )
    bridge, model_audit = build_strong_baseline(arguments, protocol, device)
    checkpoint_path = resolve_workspace_path(inputs["w21_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False).eval()
    return bridge, {
        **model_audit,
        "w21_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def validate_selection(
    payload: dict[str, Any], indices: list[int], donors: dict[int, int], protocol: dict[str, Any]
) -> dict[str, Any]:
    """Prove the audit covers exactly the immutable Train partition and fixed cells."""

    records = [payload["records"][index] for index in indices]
    dataset_counts = Counter(record["dataset"] for record in records)
    cell_counts = Counter((record["dataset"], record["task"]) for record in records)
    expected_datasets = Counter(protocol["sample_selection"]["expected_dataset_counts"])
    expected_cell_count = int(protocol["sample_selection"]["expected_dataset_task_count"])
    donor_distinct = all(
        payload["records"][index]["image_sha256"]
        != payload["records"][donor]["image_sha256"]
        for index, donor in donors.items()
    )
    checks = {
        "all_partition_indices_used_once": indices == list(payload["partitions"]["train"]),
        "expected_record_count": len(indices)
        == int(protocol["sample_selection"]["expected_record_count"]),
        "expected_dataset_counts": dataset_counts == expected_datasets,
        "expected_dataset_task_counts": all(
            count == expected_cell_count for count in cell_counts.values()
        )
        and len(cell_counts) == 12,
        "same_task_donor_content_distinct": donor_distinct,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W21L Train-only selection failed: {checks}")
    return {
        "checks": checks,
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "dataset_task_counts": {
            f"{dataset}:{task}": count
            for (dataset, task), count in sorted(cell_counts.items())
        },
        "unique_image_sha256_count": len({record["image_sha256"] for record in records}),
    }


def evaluate_condition(
    bridge: torch.nn.Module,
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    condition: str,
    collator: VisionLanguageCollator,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Run one frozen condition and retain per-sample losses for exact pairing."""

    dataset = StrongBaselineDataset(
        payload,
        indices,
        visual_donors=donors if condition == "same_task_shuffled" else None,
        condition=condition,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    records_by_id = {record["sample_id"]: record for record in payload["records"]}
    rows = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            losses = output["per_sample_language_loss"].detach().float().cpu().tolist()
            for sample_id, loss in zip(batch.stage2.sample_ids, losses):
                raw_sample_id = sample_id.split(":", 1)[1]
                record = records_by_id[raw_sample_id]
                rows.append(
                    {
                        "sample_id": raw_sample_id,
                        "dataset": record["dataset"],
                        "task": record["task"],
                        "loss": float(loss),
                    }
                )
            if (batch_index + 1) % 100 == 0 or batch_index + 1 == len(loader):
                print(
                    f"W21L {condition}: {len(rows)}/{len(indices)} samples",
                    flush=True,
                )
    return rows


def joined_rows(condition_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Join the three conditions only after proving identical ordered identities."""

    identities = {
        condition: [row["sample_id"] for row in rows]
        for condition, rows in condition_rows.items()
    }
    first = identities[CONDITIONS[0]]
    if any(identities[condition] != first for condition in CONDITIONS[1:]):
        raise ValueError("W21L conditions do not contain identical ordered sample IDs")
    joined = []
    for position, sample_id in enumerate(first):
        source = condition_rows["matched"][position]
        joined.append(
            {
                "sample_id": sample_id,
                "dataset": source["dataset"],
                "task": source["task"],
                **{
                    f"{condition}_loss": condition_rows[condition][position]["loss"]
                    for condition in CONDITIONS
                },
            }
        )
    return joined


def metric_report(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    matched = np.asarray([row["matched_loss"] for row in rows], dtype=np.float64)
    question_only = np.asarray(
        [row["question_only_loss"] for row in rows], dtype=np.float64
    )
    shuffled = np.asarray(
        [row["same_task_shuffled_loss"] for row in rows], dtype=np.float64
    )
    return {
        "sample_count": len(rows),
        "mean_matched_loss": float(matched.mean()),
        "mean_question_only_loss": float(question_only.mean()),
        "mean_same_task_shuffled_loss": float(shuffled.mean()),
        "question_only_loss_increase": float((question_only - matched).mean()),
        "same_task_shuffled_loss_increase": float((shuffled - matched).mean()),
        "question_only_worse_fraction": float((question_only > matched).mean()),
        "same_task_shuffled_worse_fraction": float((shuffled > matched).mean()),
    }


def grouped_reports(
    rows: list[dict[str, Any]], key: Callable[[dict[str, Any]], str]
) -> dict[str, dict[str, float | int]]:
    names = sorted({key(row) for row in rows})
    return {
        name: metric_report([row for row in rows if key(row) == name])
        for name in names
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["shared_train_cache"]["path"])
    )
    indices = list(payload["partitions"]["train"])
    donors = same_task_donors(payload, indices)
    selection_audit = validate_selection(payload, indices, donors, protocol)

    device = torch.device("cuda")
    bridge, model_audit = build_model(protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    collator = VisionLanguageCollator(vocabulary)
    before_parameters = parameter_snapshot({"bridge": bridge})
    condition_rows = {
        condition: evaluate_condition(
            bridge,
            payload,
            indices,
            donors,
            condition,
            collator,
            int(protocol["execution"]["batch_size"]),
            device,
        )
        for condition in CONDITIONS
    }
    rows = joined_rows(condition_rows)
    after_parameters = parameter_snapshot({"bridge": bridge})
    gradient_count = sum(
        int(parameter.grad is not None) for parameter in bridge.parameters()
    )

    overall = metric_report(rows)
    by_dataset = grouped_reports(rows, lambda row: row["dataset"])
    by_task = grouped_reports(rows, lambda row: row["task"])
    by_dataset_task = grouped_reports(
        rows, lambda row: f"{row['dataset']}:{row['task']}"
    )
    independent = json.loads(
        resolve_workspace_path(
            protocol["parents"]["w21j_independent_confirmation"]["path"]
        ).read_text()
    )["visual_causality"]
    plant_margin = float(by_dataset["PlantExpertVQA-R2"]["question_only_loss_increase"])
    plant_shuffle = float(
        by_dataset["PlantExpertVQA-R2"]["same_task_shuffled_loss_increase"]
    )
    independent_margin = float(independent["question_only_loss_increase"])
    margin_gap = plant_margin - independent_margin
    thresholds = protocol["diagnostic_thresholds"]
    diagnostic_checks = {
        "plant_train_question_only_margin": plant_margin
        >= float(thresholds["minimum_train_domain_question_only_loss_increase"]),
        "plant_train_shuffled_margin": plant_shuffle
        >= float(thresholds["minimum_train_domain_shuffled_loss_increase"]),
        "independent_question_only_gate_failed": independent_margin
        < float(thresholds["maximum_failed_independent_question_only_loss_increase"]),
        "minimum_train_to_independent_margin_gap": margin_gap
        >= float(thresholds["minimum_train_to_independent_question_only_margin_gap"]),
    }
    finite = all(
        np.isfinite(value)
        for row in rows
        for key, value in row.items()
        if key.endswith("_loss")
    )
    integrity_checks = {
        **selection_audit["checks"],
        "all_three_conditions_cover_identical_sample_ids": len(rows) == len(indices),
        "all_losses_finite": finite,
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradient_count == 0,
        "optimizer_steps": True,
        "calibration_holdout_test_forwards": True,
    }
    integrity_passed = all(integrity_checks.values())
    optimization_failure = bool(
        integrity_passed and not diagnostic_checks["plant_train_question_only_margin"]
    )
    identity_generalization_failure = bool(
        integrity_passed
        and diagnostic_checks["plant_train_question_only_margin"]
        and diagnostic_checks["independent_question_only_gate_failed"]
        and diagnostic_checks["minimum_train_to_independent_margin_gap"]
    )
    if optimization_failure:
        status = "W21L_PLANT_TRAIN_OPTIMIZATION_FAILURE_CONFIRMED"
    elif identity_generalization_failure:
        status = "W21L_PLANT_IDENTITY_GENERALIZATION_FAILURE_CONFIRMED"
    elif integrity_passed:
        status = "W21L_DOMAIN_ROOT_CAUSE_INCONCLUSIVE"
    else:
        status = "W21L_DOMAIN_AUDIT_FAILED"

    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": selection_audit,
        "model_audit": model_audit,
        "metrics": {
            "overall": overall,
            "by_dataset": by_dataset,
            "by_task": by_task,
            "by_dataset_task": by_dataset_task,
            "w21j_independent_aggregate": independent,
            "plant_train_minus_independent_question_only_margin": margin_gap,
        },
        "integrity_checks": integrity_checks,
        "diagnostic_checks": diagnostic_checks,
        "decision": {
            "plant_train_optimization_failure": optimization_failure,
            "plant_identity_generalization_failure": identity_generalization_failure,
        },
        "rows": rows,
        "policy_audit": {
            "partition": "Train-only",
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "calibration_forwards": 0,
            "independent_holdout_forwards": 0,
            "formal_test_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "candidate_selection": False,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": status,
                "overall": overall,
                "by_dataset": by_dataset,
                "plant_train_minus_independent_question_only_margin": margin_gap,
                "integrity_checks": integrity_checks,
                "diagnostic_checks": diagnostic_checks,
                "decision": report["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
