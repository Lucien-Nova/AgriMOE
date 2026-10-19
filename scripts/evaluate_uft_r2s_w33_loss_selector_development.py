#!/usr/bin/env python3
"""Evaluate a frozen, label-free W28/W29 loss selector on Development."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

W28_LABEL = "cross_fitted_group_prior_v28"
RESULT_STATUS = "W33_LOSS_SELECTOR_DEVELOPMENT_COMPLETED"
EXPECTED_STATUS = "W33_LOSS_SELECTOR_DEVELOPMENT_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_artifact(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = Path(specification["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"W33 {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W33 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("selection_inputs") != ["frozen_w28_cross_fitted", "frozen_w29_development"]
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W33 selector crossed its Development-only boundary")


def validate_frozen_result(
    result: dict[str, Any], *, label: str, expected_rows: int
) -> None:
    row_key = (
        "cross_fitted_composite_predictions"
        if "cross_fitted_composite_predictions" in result
        else "composite_predictions"
    )
    if len(result.get(row_key, ())) != expected_rows:
        raise ValueError(f"{label} composite sample count changed")
    policy = result.get("policy_audit", {})
    if (
        int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or int(policy.get("formal_consumption_markers", 0)) != 0
    ):
        raise ValueError(f"{label} crossed the Test/update boundary")


def select_rows(
    w28_rows: Sequence[dict[str, Any]],
    w29_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if len(w28_rows) != len(w29_rows):
        raise ValueError("W28/W29 Development row counts differ")
    selected: list[dict[str, Any]] = []
    source_counts = {"w28": 0, "w29": 0}
    for w28, w29 in zip(w28_rows, w29_rows):
        identity = ("sample_id", "dataset", "task_category", "answer_mode", "reference")
        if any(w28.get(key) != w29.get(key) for key in identity):
            raise ValueError(f"frozen row identity differs: {w28.get('sample_id')}")
        if w28.get("prompt_sha256") != w29.get("prompt_sha256"):
            raise ValueError(f"prompt identity differs: {w28['sample_id']}")
        if w28.get("answer_mode") == "generation":
            source, source_label = w29, "w29"
        else:
            try:
                w28_loss = float(w28["matched_language_loss"])
                w29_loss = float(w29["matched_language_loss"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"loss selector input is invalid: {w28['sample_id']}") from exc
            source, source_label = (w28, "w28") if w28_loss <= w29_loss else (w29, "w29")
        source_counts[source_label] += 1
        selected.append(
            {
                **w29,
                "prediction": source["prediction"],
                "selector_source": source_label,
                "selector_rule": (
                    "generation->w29; otherwise lower matched_language_loss; "
                    "ties->w28"
                ),
            }
        )
    return selected, source_counts


def gate_checks(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, bool]:
    primary = metrics["primary"]
    baseline_primary = baseline["primary"]
    gates = protocol["gates"]
    return {
        "complete_development_count": int(metrics["overall"]["sample_count"])
        == int(protocol["evaluation"]["sample_count"]),
        "minimum_macro_dataset_task": primary["macro_dataset_task"] >= float(gates["minimum_macro_dataset_task"]),
        "minimum_generation_token_f1": primary["answer_mode"]["generation"] >= float(gates["minimum_generation_token_f1"]),
        "minimum_short_task_correct": primary["answer_mode"]["short"] >= float(gates["minimum_short_task_correct"]),
        "maximum_any_answer_mode_drop_vs_w28": set(primary["answer_mode"]) == set(baseline_primary["answer_mode"])
        and all(
            primary["answer_mode"][name]
            >= baseline_primary["answer_mode"][name] - float(gates["maximum_any_answer_mode_drop_vs_w28"])
            for name in baseline_primary["answer_mode"]
        ),
        "maximum_any_dataset_drop_vs_w28": set(primary["dataset"]) == set(baseline_primary["dataset"])
        and all(
            primary["dataset"][name]
            >= baseline_primary["dataset"][name] - float(gates["maximum_any_dataset_drop_vs_w28"])
            for name in baseline_primary["dataset"]
        ),
        "label_free_selector": True,
        "test_and_update_boundary_preserved": True,
    }


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.resolve()
    if sha256_file(protocol_path) != args.protocol_sha256:
        raise ValueError("W33 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("W33 protocol does not authorize this selector")
    validate_boundary(protocol)
    expected_output = Path(protocol["execution"]["output"]).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("W33 output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W33 result: {args.output}")
    audit = {
        "protocol": {"path": str(protocol_path), "sha256": args.protocol_sha256},
        "artifacts": {
            name: verify_artifact(specification, name)
            for name, specification in protocol["artifacts"].items()
        },
    }
    w28_result = json.loads(Path(audit["artifacts"]["w28_result"]["path"]).read_text())
    w29_result = json.loads(Path(audit["artifacts"]["w29_result"]["path"]).read_text())
    validate_frozen_result(w28_result, label="W28 result", expected_rows=4867)
    validate_frozen_result(w29_result, label="W29 result", expected_rows=4867)
    w28_rows = w28_result["cross_fitted_composite_predictions"]
    w29_rows = w29_result["composite_predictions"]
    rows, source_counts = select_rows(w28_rows, w29_rows)
    metrics = common.grouped_metrics(rows)
    baseline = w28_result["metrics"][W28_LABEL]
    comparison = common.paired_primary_comparison(
        metrics,
        baseline,
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed"]),
    )
    checks = gate_checks(metrics, baseline, protocol)
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "raw_development_gate_passed": all(checks.values()),
        "sample_count": len(rows),
        "audit": audit,
        "selection": {
            "rule": "generation->W29; non-generation lower matched_language_loss; ties->W28",
            "source_counts": source_counts,
            "label_free": True,
        },
        "metrics": {"w33_loss_selector": metrics, W28_LABEL: baseline},
        "paired_comparison_vs_w28": comparison,
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "model_forwards": 0,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
        },
        "composite_predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "raw_development_gate_passed": report["raw_development_gate_passed"],
                "primary": metrics["primary"],
                "paired_comparison_vs_w28": comparison,
                "selection": report["selection"],
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
