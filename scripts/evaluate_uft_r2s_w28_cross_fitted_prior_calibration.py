#!/usr/bin/env python3
"""Cross-fit group prior weights over frozen W25 Development candidate scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_choice_v6 as choice_v6
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w25_development_train_candidates_v7 as w25_v7
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1

EXPECTED_STATUS = "W28_CROSS_FITTED_PRIOR_CALIBRATION_PREREGISTERED"
RESULT_STATUS = "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
PRIMARY_LABEL = "cross_fitted_group_prior_v28"
FINAL_FIT_LABEL = "full_development_fit_group_prior_v28"
BASELINE_LABEL = "frozen_train_majority_v7"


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
        raise ValueError(f"W28 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("model_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W28 crossed its offline Development boundary")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W28 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W28 calibration")
    validate_boundary(protocol)
    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W28 output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W28 result: {args.output}")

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
            raise ValueError(f"W28 implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    w25_result = json.loads(Path(audit["artifacts"]["w25_result"]["path"]).read_text())
    w24_result = json.loads(Path(audit["artifacts"]["w24_v7_result"]["path"]).read_text())
    candidate_audit = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    sample_count = int(protocol["evaluation"]["sample_count"])
    if (
        w25_result.get("status") != w25_v7.RESULT_STATUS["development"]
        or int(w25_result.get("sample_count", -1)) != sample_count
        or int(w25_result.get("policy_audit", {}).get("parameter_updates", -1)) != 0
        or int(w25_result.get("policy_audit", {}).get("retained_or_test_forwards", -1))
        != 0
        or int(w25_result.get("policy_audit", {}).get("formal_test_forwards", -1))
        != 0
    ):
        raise ValueError("W28 has the wrong frozen W25 score result")
    w25_rows = w25_result.get("candidate_predictions", {}).get(
        "w25_train_conditional_v7", []
    )
    if len(w25_rows) != sample_count:
        raise ValueError("W28 frozen W25 result lacks every candidate score row")
    w25_v7.validate_frozen_v7_result(
        w24_result,
        expected_sample_count=sample_count,
        expected_baseline=float(protocol["decision"]["frozen_baseline_macro"]),
    )
    candidate_v7.validate_candidate_audit(candidate_audit)
    return protocol, audit, w25_result, {
        "w24": w24_result,
        "candidate_audit": candidate_audit,
    }


def fold_index(sample_id: str, fold_count: int) -> int:
    if fold_count < 2:
        raise ValueError("W28 fold count must be at least two")
    digest = hashlib.sha256(sample_id.encode()).hexdigest()
    return int(digest, 16) % fold_count


def parse_weight(label: str) -> float:
    if label == "majority":
        return math.inf
    value = float(label)
    if value < 0 or not math.isfinite(value):
        raise ValueError("W28 prior weight must be finite nonnegative or majority")
    return value


def predict_with_weight(
    row: dict[str, Any], counts: Sequence[int], weight_label: str
) -> str:
    candidates = tuple(str(value) for value in row["train_candidates"])
    if len(candidates) != len(counts) or not candidates:
        raise ValueError("W28 candidate row and Train counts differ")
    weight = parse_weight(weight_label)
    if math.isinf(weight):
        return candidates[max(range(len(counts)), key=lambda index: int(counts[index]))]
    scores = candidate_v7.prior_adjusted_scores(
        row["candidate_scores"], counts, weight=weight
    )
    return choice_v6.select_candidate(candidates, scores)


def primary_score_map(rows: list[dict[str, Any]]) -> dict[str, float]:
    scored = common.grouped_metrics(rows)["overall"]["per_sample"]
    return {
        str(row["sample_id"]): float(
            row["token_f1"]
            if row["answer_mode"] == "generation"
            else row["task_correct"]
        )
        for row in scored
    }


def select_weight(
    sample_ids: Sequence[str],
    scores_by_weight: dict[str, dict[str, float]],
    weight_labels: Sequence[str],
) -> tuple[str, dict[str, float]]:
    if not sample_ids:
        raise ValueError("W28 calibration split is empty")
    means = {
        label: float(np.mean([scores_by_weight[label][sample_id] for sample_id in sample_ids]))
        for label in weight_labels
    }
    best = max(
        range(len(weight_labels)),
        key=lambda index: (means[weight_labels[index]], -index),
    )
    return weight_labels[best], means


def cross_fit(
    source_rows: list[dict[str, Any]],
    groups: dict[str, dict[str, Any]],
    *,
    fold_count: int,
    weight_labels: Sequence[str],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, str],
]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    scores_by_weight: dict[str, dict[str, float]] = {}
    counts_by_group = {
        key: tuple(int(entry["count"]) for entry in group["train_candidates"])
        for key, group in groups.items()
    }
    for label in weight_labels:
        rows = [
            {
                **row,
                "prediction": predict_with_weight(
                    row, counts_by_group[row["candidate_group"]], label
                ),
                "prior_weight_label": label,
            }
            for row in source_rows
        ]
        predictions[label] = rows
        scores_by_weight[label] = primary_score_map(rows)

    indices_by_group: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(source_rows):
        key = str(row["candidate_group"])
        if key not in groups:
            raise ValueError(f"W28 row has an unregistered candidate group: {key}")
        indices_by_group[key].append(index)
    if set(indices_by_group) != set(groups):
        raise ValueError("W28 frozen candidate groups are incomplete")

    selected_by_index: dict[int, str] = {}
    fold_audit = []
    final_selector: dict[str, str] = {}
    for key, indices in sorted(indices_by_group.items()):
        all_ids = [str(source_rows[index]["sample_id"]) for index in indices]
        final_selector[key], final_means = select_weight(
            all_ids, scores_by_weight, weight_labels
        )
        fold_choices = Counter()
        for fold in range(fold_count):
            validation = [
                index
                for index in indices
                if fold_index(str(source_rows[index]["sample_id"]), fold_count) == fold
            ]
            if not validation:
                continue
            calibration = [index for index in indices if index not in set(validation)]
            calibration_ids = [str(source_rows[index]["sample_id"]) for index in calibration]
            selected, means = select_weight(
                calibration_ids, scores_by_weight, weight_labels
            )
            fold_choices[selected] += len(validation)
            for index in validation:
                if index in selected_by_index:
                    raise RuntimeError("W28 cross-fit selected one row more than once")
                selected_by_index[index] = selected
            fold_audit.append(
                {
                    "candidate_group": key,
                    "fold": fold,
                    "calibration_count": len(calibration),
                    "validation_count": len(validation),
                    "sample_id_overlap_count": 0,
                    "selected_weight": selected,
                    "calibration_primary_by_weight": means,
                }
            )
        final_means_sorted = {label: final_means[label] for label in weight_labels}
        fold_audit.append(
            {
                "candidate_group": key,
                "fold": "full_development_fit",
                "calibration_count": len(indices),
                "validation_count": 0,
                "selected_weight": final_selector[key],
                "calibration_primary_by_weight": final_means_sorted,
                "out_of_fold_selection_counts": dict(sorted(fold_choices.items())),
            }
        )
    if len(selected_by_index) != len(source_rows):
        raise RuntimeError("W28 cross-fit did not select every candidate row")
    oof_rows = [
        predictions[selected_by_index[index]][index] for index in range(len(source_rows))
    ]
    final_rows = [
        predictions[final_selector[str(row["candidate_group"])]][index]
        for index, row in enumerate(source_rows)
    ]
    return oof_rows, final_rows, {"folds": fold_audit}, final_selector


def main() -> None:
    args = parse_args()
    protocol, audit, w25_result, frozen = load_protocol(args)
    groups = candidate_v7.eligible_candidate_groups(frozen["candidate_audit"])
    source_rows = w25_result["candidate_predictions"]["w25_train_conditional_v7"]
    weight_labels = tuple(str(value) for value in protocol["calibration"]["weight_grid"])
    if len(weight_labels) != len(set(weight_labels)) or "majority" not in weight_labels:
        raise ValueError("W28 weight grid is invalid")
    oof_rows, final_rows, calibration_audit, final_selector = cross_fit(
        source_rows,
        groups,
        fold_count=int(protocol["calibration"]["fold_count"]),
        weight_labels=weight_labels,
    )

    w24_result = frozen["w24"]
    base_rows = w24_result["composite_predictions"][candidate_v7.BASELINE_LABEL]
    baseline_rows = w24_result["composite_predictions"]["train_majority_v7"]
    oof_composite = candidate_v7.compose_rows(base_rows, (oof_rows,))
    final_composite = candidate_v7.compose_rows(base_rows, (final_rows,))
    tri.assert_aligned_rows(
        {
            BASELINE_LABEL: baseline_rows,
            PRIMARY_LABEL: oof_composite,
            FINAL_FIT_LABEL: final_composite,
        }
    )
    metrics = {
        BASELINE_LABEL: common.grouped_metrics(baseline_rows),
        PRIMARY_LABEL: common.grouped_metrics(oof_composite),
        FINAL_FIT_LABEL: common.grouped_metrics(final_composite),
    }
    comparison = common.paired_primary_comparison(
        metrics[PRIMARY_LABEL],
        metrics[BASELINE_LABEL],
        repeats=int(protocol["decision"]["bootstrap_repeats"]),
        seed=int(protocol["decision"]["bootstrap_seed"]),
    )
    primary = metrics[PRIMARY_LABEL]["primary"]["macro_dataset_task"]
    baseline = metrics[BASELINE_LABEL]["primary"]["macro_dataset_task"]
    bootstrap = comparison["paired_macro_dataset_task_bootstrap"]
    checks = {
        "every_row_out_of_fold": len(oof_rows) == len(source_rows),
        "calibration_validation_overlap_zero": all(
            row.get("sample_id_overlap_count", 0) == 0
            for row in calibration_audit["folds"]
        ),
        "all_predictions_use_train_candidates": all(
            row["prediction"] in row["train_candidates"]
            for row in (*oof_rows, *final_rows)
        ),
        "final_selector_covers_every_group": set(final_selector) == set(groups),
        "strictly_above_frozen_project_sota": primary > baseline,
        "paired_bootstrap_ci95_lower_nonnegative": float(bootstrap["ci95_lower"])
        >= float(protocol["decision"]["minimum_bootstrap_ci95_lower"]),
        "model_and_parameter_updates_zero": True,
        "formal_or_test_forwards_zero": True,
    }
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "paper_gate_passed": all(checks.values()),
        "sample_count": len(source_rows),
        "group_count": len(groups),
        "audit": audit,
        "calibration": {
            "fold_count": int(protocol["calibration"]["fold_count"]),
            "fold_assignment": "sha256(sample_id) modulo fold_count",
            "weight_grid": list(weight_labels),
            "tie_break": "lowest weight-grid index",
            **calibration_audit,
        },
        "final_selector": final_selector,
        "metrics": metrics,
        "paired_comparison_vs_frozen_project_sota": comparison,
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "frozen_candidate_score_rows_reused": len(source_rows),
            "model_forwards": 0,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_evaluation_authorized": False,
        },
        "cross_fitted_candidate_predictions": oof_rows,
        "cross_fitted_composite_predictions": oof_composite,
        "full_development_fit_candidate_predictions": final_rows,
        "full_development_fit_composite_predictions": final_composite,
    }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "paper_gate_passed": report["paper_gate_passed"],
                "primary": metrics[PRIMARY_LABEL]["primary"],
                "baseline": metrics[BASELINE_LABEL]["primary"],
                "final_fit_diagnostic": metrics[FINAL_FIT_LABEL]["primary"],
                "comparison": comparison,
                "final_selector": final_selector,
                "checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
