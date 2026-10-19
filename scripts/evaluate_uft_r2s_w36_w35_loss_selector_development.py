#!/usr/bin/env python3
"""Evaluate a preregistered label-free selector over frozen W35 and W28 rows."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

EXPECTED_STATUS = "W36_W35_LOSS_SELECTOR_DEVELOPMENT_PREREGISTERED_RETRY_2"
RESULT_STATUS = "W36_W35_LOSS_SELECTOR_DEVELOPMENT_COMPLETED"
W35_STATUS = "W35_ANSWER_MODE_DEVELOPMENT_COMPLETED"
W28_STATUS = "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
W28_LABEL = "cross_fitted_group_prior_v28"
W36_LABEL = "w36_w35_loss_selector"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_artifact(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = Path(specification["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"W36 {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W36 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("model_forwards", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("selection_inputs")
        != ["frozen_w35_development", "frozen_w28_cross_fitted"]
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W36 selector crossed its Development-only boundary")


def _policy_is_zero(policy: dict[str, Any], *, model_key: str) -> bool:
    return (
        int(policy.get(model_key, -1)) == 0
        and int(policy.get("optimizer_steps", -1)) == 0
        and int(policy.get("parameter_updates", -1)) == 0
        and int(policy.get("retained_or_test_forwards", -1)) == 0
        and int(policy.get("formal_test_forwards", -1)) == 0
        and int(policy.get("formal_consumption_markers", 0)) == 0
        and policy.get("formal_evaluation_authorized") is False
    )


def validate_frozen_inputs(
    w35: dict[str, Any], w28: dict[str, Any], expected_rows: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    w35_rows = w35.get("composite_predictions", [])
    w28_rows = w28.get("cross_fitted_composite_predictions", [])
    if (
        w35.get("status") != W35_STATUS
        or w35.get("raw_development_gate_passed") is not False
        or len(w35_rows) != expected_rows
        or not _policy_is_zero(w35.get("policy_audit", {}), model_key="optimizer_steps")
    ):
        raise ValueError("W36 W35 input is not a complete frozen Development result")
    if (
        w28.get("status") != W28_STATUS
        or w28.get("paper_gate_passed") is not True
        or len(w28_rows) != expected_rows
        or not _policy_is_zero(w28.get("policy_audit", {}), model_key="model_forwards")
    ):
        raise ValueError("W36 W28 input is not a complete frozen Development control")
    return w35_rows, w28_rows


def _same_identity(w35: dict[str, Any], w28: dict[str, Any]) -> bool:
    keys = (
        "sample_id",
        "dataset",
        "task_category",
        "answer_mode",
        "reference",
        "prompt_sha256",
    )
    return all(w35.get(key) == w28.get(key) for key in keys)


def select_rows(
    w35_rows: Sequence[dict[str, Any]], w28_rows: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if len(w35_rows) != len(w28_rows):
        raise ValueError("W35/W28 Development row counts differ")
    selected: list[dict[str, Any]] = []
    source_counts = {"w28": 0, "w35": 0}
    for w35, w28 in zip(w35_rows, w28_rows):
        if not _same_identity(w35, w28):
            raise ValueError(f"frozen row identity differs: {w35.get('sample_id')}")
        if w35.get("answer_mode") == "generation":
            source, source_label = w35, "w35"
        else:
            try:
                w35_loss = float(w35["matched_language_loss"])
                w28_loss = float(w28["matched_language_loss"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"W36 matched-loss selector input is invalid: {w35.get('sample_id')}"
                ) from exc
            if not math.isfinite(w35_loss) or not math.isfinite(w28_loss):
                raise ValueError(f"W36 matched losses are non-finite: {w35.get('sample_id')}")
            source, source_label = (w28, "w28") if w28_loss <= w35_loss else (w35, "w35")
        source_counts[source_label] += 1
        selected.append(
            {
                **w35,
                "prediction": source["prediction"],
                "selector_source": source_label,
                "selector_rule": (
                    "generation->w35; non-generation lower matched_language_loss; "
                    "ties->w28"
                ),
            }
        )
    return selected, source_counts


def gate_checks(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
    protocol: dict[str, Any],
    rows: Sequence[dict[str, Any]],
) -> dict[str, bool]:
    primary = metrics["primary"]
    baseline_primary = baseline["primary"]
    gates = protocol["gates"]
    return {
        "complete_development_count": len(rows)
        == int(protocol["evaluation"]["sample_count"]),
        "all_predictions_from_frozen_inputs": all(
            row.get("selector_source") in {"w28", "w35"}
            for row in rows
        ),
        "minimum_macro_dataset_task": primary["macro_dataset_task"]
        >= float(gates["minimum_macro_dataset_task"]),
        "minimum_generation_token_f1": primary["answer_mode"]["generation"]
        >= float(gates["minimum_generation_token_f1"]),
        "minimum_short_task_correct": primary["answer_mode"]["short"]
        >= float(gates["minimum_short_task_correct"]),
        "maximum_any_answer_mode_drop_vs_w28": set(primary["answer_mode"])
        == set(baseline_primary["answer_mode"])
        and all(
            primary["answer_mode"][name]
            >= baseline_primary["answer_mode"][name]
            - float(gates["maximum_any_answer_mode_drop_vs_w28"])
            for name in baseline_primary["answer_mode"]
        ),
        "maximum_any_dataset_drop_vs_w28": set(primary["dataset"])
        == set(baseline_primary["dataset"])
        and all(
            primary["dataset"][name]
            >= baseline_primary["dataset"][name]
            - float(gates["maximum_any_dataset_drop_vs_w28"])
            for name in baseline_primary["dataset"]
        ),
        "label_free_task_metric_selection": True,
        "test_and_update_boundary_preserved": True,
    }


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W36 protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("W36 protocol does not authorize this selector")
    validate_boundary(protocol)
    expected_output = Path(protocol["execution"]["output"]).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("W36 output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W36 result: {args.output}")

    audit = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "artifacts": {
            name: verify_artifact(specification, name)
            for name, specification in protocol["artifacts"].items()
        },
        "implementation": {},
    }
    for relative, expected in protocol["implementation_sha256"].items():
        path = Path(__file__).resolve().parents[1] / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W36 implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path),
            "sha256": observed_file,
        }

    w35 = json.loads(Path(audit["artifacts"]["w35_evaluation_result"]["path"]).read_text())
    w28 = json.loads(Path(audit["artifacts"]["w28_result"]["path"]).read_text())
    w35_rows, w28_rows = validate_frozen_inputs(
        w35, w28, int(protocol["evaluation"]["sample_count"])
    )
    rows, source_counts = select_rows(w35_rows, w28_rows)
    metrics = common.grouped_metrics(rows)
    baseline = w28["metrics"][W28_LABEL]
    comparison = common.paired_primary_comparison(
        metrics,
        baseline,
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed"]),
    )
    checks = gate_checks(metrics, baseline, protocol, rows)
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "development_gate_passed": all(checks.values()),
        "sample_count": len(rows),
        "audit": audit,
        "selection": {
            "rule": (
                "generation->w35; non-generation lower matched_language_loss; "
                "ties->w28"
            ),
            "source_counts": source_counts,
            "label_free_task_metric_selection": True,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "metrics": {W36_LABEL: metrics, W28_LABEL: baseline},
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
                "development_gate_passed": report["development_gate_passed"],
                "primary": metrics["primary"],
                "selection": report["selection"],
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
