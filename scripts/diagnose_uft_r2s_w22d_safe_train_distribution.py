#!/usr/bin/env python3
"""Decompose W21 visual utility over safe Plant Train-source distributions."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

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


EXPECTED_STATUS = "W22D_SAFE_TRAIN_DISTRIBUTION_DIAGNOSIS_PREREGISTERED"
TASKS = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify lineage before loading any answer text or model tensor."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22D protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22D")
    output_key = "smoke_output" if args.mode == "smoke" else "formal_output"
    expected_output = resolve_workspace_path(protocol["evaluation"][output_key])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22D output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22D output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W22D parent status differs: {name}")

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


def split_indices(
    payload: dict[str, Any], protocol: dict[str, Any]
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Recover the three immutable Plant slices from W22A's cache lineage."""

    train_indices = list(payload["partitions"]["train"])
    plant_train = [
        index
        for index in train_indices
        if payload["records"][index]["dataset"] == "PlantExpertVQA-R2"
    ]
    expected_reference = int(protocol["selection"]["reference"]["expected_records"])
    slices = {
        "reference": plant_train[:expected_reference],
        "expansion_diagnostic": plant_train[expected_reference:],
        "internal_validation": list(payload["partitions"]["internal_validation"]),
    }
    checks: dict[str, bool] = {}
    split_audit: dict[str, Any] = {}
    for split, indices in slices.items():
        records = [payload["records"][index] for index in indices]
        task_counts = Counter(record["task"] for record in records)
        expected = protocol["selection"][split]
        checks[f"{split}_record_count"] = len(indices) == int(
            expected["expected_records"]
        )
        checks[f"{split}_task_counts"] = set(task_counts) == set(TASKS) and all(
            task_counts[task] == int(expected["expected_records_per_task"])
            for task in TASKS
        )
        checks[f"{split}_plant_only"] = all(
            record["dataset"] == "PlantExpertVQA-R2" for record in records
        )
        split_audit[split] = {
            "record_count": len(indices),
            "task_counts": dict(sorted(task_counts.items())),
            "unique_image_count": len(
                {record["image_sha256"] for record in records}
            ),
        }
    image_sets = {
        split: {payload["records"][index]["image_sha256"] for index in indices}
        for split, indices in slices.items()
    }
    checks["three_splits_content_disjoint"] = not (
        image_sets["reference"] & image_sets["expansion_diagnostic"]
        or image_sets["reference"] & image_sets["internal_validation"]
        or image_sets["expansion_diagnostic"] & image_sets["internal_validation"]
    )
    if not all(checks.values()):
        raise RuntimeError(f"W22D selection failed: {checks}")
    return slices, {"checks": checks, "splits": split_audit}


def first_per_task(
    payload: dict[str, Any], indices: list[int], records_per_task: int
) -> list[int]:
    """Build a deterministic task-balanced Smoke subset."""

    selected = []
    counts = Counter()
    for index in indices:
        task = payload["records"][index]["task"]
        if counts[task] < records_per_task:
            selected.append(index)
            counts[task] += 1
    if set(counts) != set(TASKS) or any(counts[task] != records_per_task for task in TASKS):
        raise RuntimeError(f"W22D Smoke could not balance tasks: {counts}")
    return selected


def normalize_template(
    text: str, record: dict[str, Any], maximum_tokens: int | None = None
) -> str:
    """Normalize entity-bearing generated text without external lexical resources."""

    normalized = text.lower().replace("_", " ")
    for field, marker in (("crop", "{crop}"), ("disease", "{disease}")):
        value = str(record.get(field, "")).lower().replace("_", " ").strip()
        if value:
            normalized = normalized.replace(value, marker)
    normalized = re.sub(r"\d+(?:\.\d+)?", "{num}", normalized)
    tokens = re.findall(r"\{[^}]+\}|[a-z]+", normalized)
    if maximum_tokens is not None:
        tokens = tokens[:maximum_tokens]
    return " ".join(tokens)


def masked_visual_means(
    payload: dict[str, Any], indices: list[int], chunk_size: int = 128
) -> np.ndarray:
    """Pool cached visual tokens in bounded CPU chunks."""

    outputs = []
    for start in range(0, len(indices), chunk_size):
        selected = indices[start : start + chunk_size]
        tokens = payload["visual_tokens"][selected].float()
        mask = payload["visual_mask"][selected].unsqueeze(-1).float()
        pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        outputs.append(functional.normalize(pooled, dim=-1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def nearest_reference_visual_similarity(
    payload: dict[str, Any], reference_indices: list[int], target_indices: list[int]
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute same-task nearest-reference cosine and fixed task quartiles."""

    reference_features = masked_visual_means(payload, reference_indices)
    target_features = masked_visual_means(payload, target_indices)
    reference_by_task: dict[str, list[int]] = {task: [] for task in TASKS}
    target_by_task: dict[str, list[int]] = {task: [] for task in TASKS}
    for position, index in enumerate(reference_indices):
        reference_by_task[payload["records"][index]["task"]].append(position)
    for position, index in enumerate(target_indices):
        target_by_task[payload["records"][index]["task"]].append(position)

    similarities: dict[str, float] = {}
    thresholds: dict[str, float] = {}
    for task in TASKS:
        reference = reference_features[reference_by_task[task]]
        target_positions = target_by_task[task]
        target = target_features[target_positions]
        nearest = np.max(target @ reference.T, axis=1)
        thresholds[task] = float(np.quantile(nearest, 0.25))
        for position, similarity in zip(target_positions, nearest):
            sample_id = payload["records"][target_indices[position]]["sample_id"]
            similarities[sample_id] = float(similarity)
    return similarities, thresholds


def parent_rows(
    protocol: dict[str, Any], payload: dict[str, Any], slices: dict[str, list[int]]
) -> dict[str, list[dict[str, Any]]]:
    """Reuse preregistered frozen losses instead of repeating safe forwards."""

    w21l = json.loads(
        resolve_workspace_path(protocol["parents"]["w21l_full_train_audit"]["path"])
        .read_text()
    )
    w22b = json.loads(
        resolve_workspace_path(protocol["parents"]["w22b_internal_control"]["path"])
        .read_text()
    )
    reference_ids = {
        payload["records"][index]["sample_id"] for index in slices["reference"]
    }
    internal_ids = {
        payload["records"][index]["sample_id"]
        for index in slices["internal_validation"]
    }
    reference = [row for row in w21l["rows"] if row["sample_id"] in reference_ids]
    internal = [row for row in w22b["rows"] if row["sample_id"] in internal_ids]
    if {row["sample_id"] for row in reference} != reference_ids:
        raise ValueError("W22D reference identities differ from W21L")
    if {row["sample_id"] for row in internal} != internal_ids:
        raise ValueError("W22D internal identities differ from W22B")
    return {"reference": reference, "internal_validation": internal}


def decorate_target_rows(
    payload: dict[str, Any],
    rows: list[dict[str, Any]],
    split: str,
    reference_indices: list[int],
    visual_similarities: dict[str, float],
    visual_thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    """Attach only preregistered factor labels; raw answers stay out of reports."""

    record_by_id = {record["sample_id"]: record for record in payload["records"]}
    references = [payload["records"][index] for index in reference_indices]
    entity_counts = Counter((record["crop"], record["disease"]) for record in references)
    question_counts = Counter(
        normalize_template(record["question"], record) for record in references
    )
    answer_counts = Counter(
        normalize_template(record["answer"], record, maximum_tokens=12)
        for record in references
    )
    decorated = []
    for row in rows:
        record = record_by_id[row["sample_id"]]
        entity_exposure = entity_counts[(record["crop"], record["disease"])]
        question_exposure = question_counts[
            normalize_template(record["question"], record)
        ]
        answer_exposure = answer_counts[
            normalize_template(record["answer"], record, maximum_tokens=12)
        ]
        similarity = visual_similarities[row["sample_id"]]
        decorated.append(
            {
                **row,
                "split": split,
                "crop": record["crop"],
                "disease": record["disease"],
                "entity_reference_exposure": int(entity_exposure),
                "entity_coverage": "low_0_4" if entity_exposure <= 4 else "high_5_plus",
                "question_template_reference_exposure": int(question_exposure),
                "question_template_coverage": "unseen" if question_exposure == 0 else "seen",
                "answer_template_reference_exposure": int(answer_exposure),
                "answer_template_coverage": "unseen" if answer_exposure == 0 else "seen",
                "visual_nearest_reference_cosine": similarity,
                "visual_coverage": (
                    "low_q1"
                    if similarity <= visual_thresholds[record["task"]]
                    else "high_q2_q4"
                ),
            }
        )
    return decorated


def factor_report(
    rows: list[dict[str, Any]], field: str, low_name: str, high_name: str,
    thresholds: dict[str, Any]
) -> dict[str, Any]:
    """Apply the fixed low-versus-high causal-margin decision rule."""

    low_rows = [row for row in rows if row[field] == low_name]
    high_rows = [row for row in rows if row[field] == high_name]
    low_metrics = metric_report(low_rows) if low_rows else {"sample_count": 0}
    high_metrics = metric_report(high_rows) if high_rows else {"sample_count": 0}
    minimum_support = int(thresholds["minimum_actionable_subgroup_support"])
    minimum_margin = float(thresholds["minimum_visual_causality_loss_increase"])
    minimum_gap = float(thresholds["minimum_low_vs_high_margin_gap"])
    low_margin = float(low_metrics.get("question_only_loss_increase", float("nan")))
    high_margin = float(high_metrics.get("question_only_loss_increase", float("nan")))
    checks = {
        "low_support_actionable": len(low_rows) >= minimum_support,
        "high_support_actionable": len(high_rows) >= minimum_support,
        "low_margin_collapses": len(low_rows) > 0 and low_margin < minimum_margin,
        "high_margin_passes": len(high_rows) > 0 and high_margin >= minimum_margin,
        "minimum_high_minus_low_gap": (
            len(low_rows) > 0 and len(high_rows) > 0 and high_margin - low_margin >= minimum_gap
        ),
    }
    supported = all(checks.values())
    return {
        "field": field,
        "low_group": low_name,
        "high_group": high_name,
        "low": low_metrics,
        "high": high_metrics,
        "high_minus_low_question_only_margin": (
            high_margin - low_margin if low_rows and high_rows else None
        ),
        "checks": checks,
        "supported": supported,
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
    slices, selection_audit = split_indices(payload, protocol)
    expansion_indices = list(slices["expansion_diagnostic"])
    if args.mode == "smoke":
        expansion_indices = first_per_task(
            payload,
            expansion_indices,
            int(protocol["evaluation"]["smoke_records_per_task"]),
        )
    donors = same_task_donors(payload, expansion_indices)
    donor_distinct = all(
        payload["records"][index]["image_sha256"]
        != payload["records"][donor]["image_sha256"]
        for index, donor in donors.items()
    )
    if not donor_distinct:
        raise ValueError("W22D wrong-image donor retained matched content")

    device = torch.device("cuda")
    model_protocol = {**protocol, "execution": {"seed": seed}}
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
            expansion_indices,
            donors,
            condition,
            collator,
            int(protocol["evaluation"]["batch_size"]),
            device,
        )
        for condition in CONDITIONS
    }
    expansion_rows = joined_rows(condition_rows)
    after_parameters = parameter_snapshot({"bridge": bridge})
    gradient_count = sum(
        int(parameter.grad is not None) for parameter in bridge.parameters()
    )

    target_indices = list(expansion_indices)
    if args.mode == "formal":
        target_indices.extend(slices["internal_validation"])
    visual_similarities, visual_thresholds = nearest_reference_visual_similarity(
        payload, slices["reference"], target_indices
    )
    expansion_rows = decorate_target_rows(
        payload,
        expansion_rows,
        "expansion_diagnostic",
        slices["reference"],
        visual_similarities,
        visual_thresholds,
    )

    rows = list(expansion_rows)
    reused_rows: dict[str, list[dict[str, Any]]] = {}
    if args.mode == "formal":
        reused_rows = parent_rows(protocol, payload, slices)
        internal_rows = decorate_target_rows(
            payload,
            reused_rows["internal_validation"],
            "internal_validation",
            slices["reference"],
            visual_similarities,
            visual_thresholds,
        )
        rows.extend(internal_rows)

    finite_losses = all(
        np.isfinite(value)
        for row in rows
        for key, value in row.items()
        if key.endswith("_loss")
    )
    finite_similarities = all(
        np.isfinite(row["visual_nearest_reference_cosine"]) for row in rows
    )
    integrity_checks = {
        "selection_preregistration_passed": all(selection_audit["checks"].values()),
        "same_task_donor_content_distinct": donor_distinct,
        "three_conditions_cover_identical_expansion_ids": len(expansion_rows)
        == len(expansion_indices),
        "all_losses_finite": finite_losses,
        "all_visual_similarities_finite": finite_similarities,
        "parameter_storage_and_version_unchanged": before_parameters
        == after_parameters,
        "parameter_gradients_created": gradient_count == 0,
        "optimizer_steps": True,
    }

    factor_reports: dict[str, Any] = {}
    supported_factors: list[str] = []
    if args.mode == "formal":
        thresholds = protocol["diagnostic_thresholds"]
        specifications = {
            "entity_exposure": ("entity_coverage", "low_0_4", "high_5_plus"),
            "question_template": ("question_template_coverage", "unseen", "seen"),
            "answer_template": ("answer_template_coverage", "unseen", "seen"),
            "visual_distribution": ("visual_coverage", "low_q1", "high_q2_q4"),
        }
        for name, (field, low_name, high_name) in specifications.items():
            report = factor_report(rows, field, low_name, high_name, thresholds)
            factor_reports[name] = report
            if report["supported"]:
                supported_factors.append(name)

    if not all(integrity_checks.values()):
        status = "W22D_INTEGRITY_FAILED"
    elif args.mode == "smoke":
        status = "W22D_SMOKE_PASS"
    elif len(supported_factors) >= int(
        protocol["diagnostic_thresholds"][
            "minimum_factor_failure_count_for_root_cause"
        ]
    ):
        status = "W22D_SAFE_TRAIN_FACTOR_SUPPORTED"
    else:
        status = "W22D_OBSERVED_SAFE_TRAIN_FACTORS_REJECTED"

    metrics: dict[str, Any] = {
        "expansion_diagnostic": metric_report(expansion_rows),
        "expansion_by_task": grouped_reports(expansion_rows, lambda row: row["task"]),
    }
    if args.mode == "formal":
        metrics.update(
            {
                "reference": metric_report(reused_rows["reference"]),
                "internal_validation": metric_report(
                    [row for row in rows if row["split"] == "internal_validation"]
                ),
                "target_combined": metric_report(rows),
                "target_by_split": grouped_reports(rows, lambda row: row["split"]),
                "target_by_task": grouped_reports(rows, lambda row: row["task"]),
            }
        )

    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection_audit": selection_audit,
        "model_audit": model_audit,
        "metrics": metrics,
        "visual_similarity_task_q1_thresholds": visual_thresholds,
        "factor_reports": factor_reports,
        "supported_factors": supported_factors,
        "integrity_checks": integrity_checks,
        "rows": rows,
        "policy_audit": {
            "safe_train_source_only": True,
            "new_expansion_forwards": len(expansion_indices) * len(CONDITIONS),
            "reused_reference_rows": len(reused_rows.get("reference", [])),
            "reused_internal_validation_rows": len(
                reused_rows.get("internal_validation", [])
            ),
            "parameter_updates": 0,
            "optimizer_steps": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "candidate_selection": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": status,
                "metrics": metrics,
                "factor_reports": factor_reports,
                "supported_factors": supported_factors,
                "integrity_checks": integrity_checks,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
