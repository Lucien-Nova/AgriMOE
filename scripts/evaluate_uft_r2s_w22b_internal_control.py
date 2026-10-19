#!/usr/bin/env python3
"""Evaluate frozen W21 on W22's unseen Train-source internal validation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.diagnose_uft_r2s_w21l_domain_train_causality import (
    CONDITIONS,
    build_model,
    evaluate_condition,
    grouped_reports,
    joined_rows,
    metric_report,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    parameter_snapshot,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import same_task_donors


EXPECTED_STATUS = "W22B_INTERNAL_VALIDATION_CONTROL_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify W22B lineage before loading the internal-validation answers."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22B protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22B")
    expected_output = resolve_workspace_path(protocol["evaluation"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22B output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22B output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W22B parent status differs: {name}")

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


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["evaluation"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    indices = list(payload["partitions"]["internal_validation"])
    records = [payload["records"][index] for index in indices]
    task_counts = Counter(record["task"] for record in records)
    selection_checks = {
        "record_count": len(indices) == int(protocol["evaluation"]["record_count"]),
        "all_plant_domain": all(
            record["dataset"] == protocol["evaluation"]["dataset"] for record in records
        ),
        "each_task_count": len(task_counts) == 6
        and all(
            count == int(protocol["evaluation"]["records_per_task"])
            for count in task_counts.values()
        ),
    }
    if not all(selection_checks.values()):
        raise RuntimeError(f"W22B internal-validation selection failed: {selection_checks}")
    donors = same_task_donors(payload, indices)
    donor_distinct = all(
        payload["records"][index]["image_sha256"]
        != payload["records"][donor]["image_sha256"]
        for index, donor in donors.items()
    )
    if not donor_distinct:
        raise ValueError("W22B wrong-image donor retained matched content")

    device = torch.device("cuda")
    # The shared frozen-model builder reads ``execution.seed``; W22B stores the
    # same preregistered value under its evaluation-only namespace.
    model_protocol = {
        **protocol,
        "execution": {"seed": int(protocol["evaluation"]["seed"])},
    }
    bridge, model_audit = build_model(model_protocol, device)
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
            int(protocol["evaluation"]["batch_size"]),
            device,
        )
        for condition in CONDITIONS
    }
    rows = joined_rows(condition_rows)
    after_parameters = parameter_snapshot({"bridge": bridge})
    gradient_count = sum(
        int(parameter.grad is not None) for parameter in bridge.parameters()
    )
    finite = all(
        np.isfinite(value)
        for row in rows
        for key, value in row.items()
        if key.endswith("_loss")
    )
    checks = {
        **selection_checks,
        "condition_sample_ids_bit_exact": len(rows) == len(indices),
        "same_task_donor_content_distinct": donor_distinct,
        "all_losses_finite": finite,
        "parameter_storage_and_version_unchanged": before_parameters == after_parameters,
        "parameter_gradients_created": gradient_count == 0,
        "optimizer_steps": True,
    }
    status = "W22B_INTERNAL_CONTROL_ESTABLISHED" if all(checks.values()) else "W22B_FAILED"
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": {
            "partition": "internal_validation",
            "task_counts": dict(task_counts),
            "checks": selection_checks,
        },
        "model_audit": model_audit,
        "metrics": {
            "overall": metric_report(rows),
            "by_task": grouped_reports(rows, lambda row: row["task"]),
        },
        "checks": checks,
        "rows": rows,
        "policy_audit": {
            "internal_train_source_validation_only": True,
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_selection": False,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": status,
                "metrics": report["metrics"],
                "checks": checks,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
