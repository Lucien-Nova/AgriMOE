#!/usr/bin/env python3
"""Reevaluate W22G/W22J with a true zero-token visual-prefix control."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22j_decoder_conditioning as w22j
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    load_potential_state,
)


EXPECTED_STATUS = "W22L_TRUE_NO_VISUAL_PREFIX_REEVALUATION_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify W22L, its immutable results, and all inherited runtime files."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22L protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22L")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22L output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22L output: {args.output}")

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            parent_payloads[name] = payload
            required = specification.get("required_status")
            if required is not None and payload.get("status") != required:
                raise ValueError(f"W22L parent status differs: {name}")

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
    inherited = w22j.verify_inherited_inputs(parent_payloads["w22h_protocol"])
    return protocol, parent_payloads, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
        "inherited_runtime_inputs": inherited,
    }


def build_candidate(
    protocol: dict[str, Any],
    parent_protocol: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct C2 and load one exact Train-only candidate checkpoint."""

    model_protocol = {
        **parent_protocol,
        "execution": {"seed": int(protocol["evaluation"]["seed"])},
        "architecture": {
            **parent_protocol["architecture"],
            "dedicated_question_queries": 4,
        },
    }
    bridge, audit = source.build_model(model_protocol, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False).eval()
    return bridge, {
        **audit,
        "candidate_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def evaluate_true_text_only(
    bridge: torch.nn.Module,
    payload: dict[str, Any],
    indices: list[int],
    vocabulary: ConceptVocabulary,
    batch_size: int,
    device: torch.device,
    label: str,
) -> list[dict[str, Any]]:
    """Run Stage2 unchanged but remove all visual-prefix tokens before Qwen."""

    loader = DataLoader(
        StrongBaselineDataset(payload, indices, condition="matched"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    records = {record["sample_id"]: record for record in payload["records"]}
    rows = []
    with torch.no_grad(), bridge.without_visual_prefix():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            losses = output["per_sample_language_loss"].float().cpu().tolist()
            for sample_id, loss in zip(batch.stage2.sample_ids, losses):
                raw_sample_id = sample_id.split(":", 1)[1]
                rows.append(
                    {
                        "sample_id": raw_sample_id,
                        "dataset": records[raw_sample_id]["dataset"],
                        "task": records[raw_sample_id]["task"],
                        "true_text_only_loss": float(loss),
                    }
                )
            if (batch_index + 1) % 25 == 0 or batch_index + 1 == len(loader):
                print(
                    f"W22L {label} true_text_only: {len(rows)}/{len(indices)}",
                    flush=True,
                )
    return rows


def gate_report(
    rows: list[dict[str, Any]], selection: dict[str, Any]
) -> dict[str, Any]:
    """Recompute the unchanged W22J gates after replacing only question-only."""

    overall = source.metric_report(rows)
    by_task = source.grouped_reports(rows, lambda row: row["task"])
    by_category = source.grouped_reports(rows, lambda row: row["source_category"])
    values = {
        "overall_question_only": float(overall["question_only_loss_increase"]),
        "overall_wrong_image": float(overall["same_task_shuffled_loss_increase"]),
        "diagnostic_reasoning_question_only": float(
            by_task["diagnostic_reasoning"]["question_only_loss_increase"]
        ),
        "diagnostic_reasoning_wrong_image": float(
            by_task["diagnostic_reasoning"]["same_task_shuffled_loss_increase"]
        ),
        "visual_symptom_analysis_question_only": float(
            by_task["visual_symptom_analysis"]["question_only_loss_increase"]
        ),
        "visual_symptom_analysis_wrong_image": float(
            by_task["visual_symptom_analysis"]["same_task_shuffled_loss_increase"]
        ),
        "visual_attribute_grounding_question_only": float(
            by_category[source.VISUAL_ATTRIBUTE]["question_only_loss_increase"]
        ),
        "detailed_verification_wrong_image": float(
            by_category[source.DETAILED_VERIFICATION][
                "same_task_shuffled_loss_increase"
            ]
        ),
    }
    checks = {
        "overall_question_only": values["overall_question_only"]
        >= float(selection["minimum_overall_question_only_loss_increase"]),
        "overall_wrong_image": values["overall_wrong_image"]
        >= float(selection["minimum_overall_wrong_image_loss_increase"]),
        "diagnostic_reasoning_question_only": values[
            "diagnostic_reasoning_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "diagnostic_reasoning_wrong_image": values["diagnostic_reasoning_wrong_image"]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_symptom_analysis_question_only": values[
            "visual_symptom_analysis_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "visual_symptom_analysis_wrong_image": values[
            "visual_symptom_analysis_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_attribute_grounding_question_only": values[
            "visual_attribute_grounding_question_only"
        ]
        >= float(
            selection["minimum_visual_attribute_grounding_question_only_loss_increase"]
        ),
        "detailed_verification_wrong_image": values[
            "detailed_verification_wrong_image"
        ]
        >= float(selection["minimum_detailed_verification_wrong_image_loss_increase"]),
        "matched_loss_non_degraded": float(overall["mean_matched_loss"])
        <= float(selection["maximum_internal_matched_loss"]),
        "all_values_finite": all(np.isfinite(value) for value in values.values()),
    }
    return {
        "overall": overall,
        "by_task": by_task,
        "by_source_category": by_category,
        "gate_values": values,
        "checks": checks,
        "passed": all(checks.values()),
    }


def reclassify_candidate(
    historical: dict[str, Any],
    true_rows: list[dict[str, Any]],
    categories: dict[str, str],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Join true text-only losses to immutable matched and wrong-image rows."""

    historical_rows = historical["validation"]["rows"]
    true_by_id = {row["sample_id"]: row["true_text_only_loss"] for row in true_rows}
    if len(true_by_id) != len(true_rows):
        raise ValueError("W22L true text-only identities are not unique")
    historical_ids = [row["sample_id"] for row in historical_rows]
    if set(historical_ids) != set(true_by_id):
        raise ValueError("W22L identities differ from the historical validation")
    rows = []
    for row in historical_rows:
        rows.append(
            {
                **row,
                "historical_pseudo_question_only_loss": row["question_only_loss"],
                "question_only_loss": true_by_id[row["sample_id"]],
                "source_category": categories[row["sample_id"]],
            }
        )
    report = gate_report(rows, selection)
    report["historical_gate_values"] = historical["validation"]["gate_values"]
    report["question_only_control_delta"] = {
        key: report["gate_values"][key]
        - historical["validation"]["gate_values"][key]
        for key in report["gate_values"]
        if "question_only" in key
    }
    report["rows"] = rows
    return report


def main() -> None:
    args = parse_args()
    protocol, parents, artifact_audit = load_protocol(args)
    seed = int(protocol["evaluation"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    parent_protocol = parents["w22h_protocol"]
    cache_path = resolve_workspace_path(parent_protocol["runtime_inputs"]["expanded_cache"]["path"])
    parquet_path = resolve_workspace_path(parent_protocol["runtime_inputs"]["plant_train_parquet"]["path"])
    payload = load_private_mmap_cache(cache_path)
    indices = list(payload["partitions"]["internal_validation"])
    if len(indices) != int(protocol["evaluation"]["records"]):
        raise ValueError("W22L internal-validation count differs")
    categories, category_audit = source.source_categories(payload, parquet_path)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(parent_protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    selection = parents["w22j_protocol"]["internal_selection"]
    device = torch.device("cuda")

    candidates = {}
    model_audit = {}
    for label in protocol["evaluation"]["candidate_order"]:
        checkpoint_path = resolve_workspace_path(protocol["parents"][f"{label}_checkpoint"]["path"])
        bridge, audit = build_candidate(protocol, parent_protocol, checkpoint_path, device)
        true_rows = evaluate_true_text_only(
            bridge,
            payload,
            indices,
            vocabulary,
            int(protocol["evaluation"]["micro_batch_size"]),
            device,
            label,
        )
        candidates[label] = reclassify_candidate(
            parents[f"{label}_result"], true_rows, categories, selection
        )
        model_audit[label] = audit
        del bridge
        torch.cuda.empty_cache()

    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22L_TRUE_NO_VISUAL_PREFIX_REEVALUATION_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "candidates": candidates,
        "decision": {
            "w22g_passed_corrected_gates": candidates["w22g"]["passed"],
            "w22j_passed_corrected_gates": candidates["w22j"]["passed"],
            "remaining_w22j_failed_gates": [
                name
                for name, passed in candidates["w22j"]["checks"].items()
                if not passed
            ],
        },
        "policy_audit": {
            "safe_internal_validation_only": True,
            "model_parameter_updates": 0,
            "optimizer_steps": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps({"status": result["status"], "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
