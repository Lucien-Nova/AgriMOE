#!/usr/bin/env python3
"""Apply a preregistered frozen-output loss selector to W38 and W28 rows."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common

EXPECTED_STATUS = "W38_W28_LOSS_SELECTOR_DEVELOPMENT_PREREGISTERED"
RESULT_STATUS = "W38_W28_LOSS_SELECTOR_DEVELOPMENT_COMPLETED"
W38_STATUS = "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_DEVELOPMENT_COMPLETED"
W28_STATUS = "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
W38_LABEL = "w38_structured_rescue_raw"
W28_LABEL = "cross_fitted_group_prior_v28"
SELECTOR_LABEL = "w38_w28_loss_selector"
IDENTITY_KEYS = (
    "sample_id",
    "dataset",
    "task_category",
    "task_id",
    "answer_mode",
    "reference",
    "options",
    "valid_letters",
    "prompt_sha256",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verify_artifact(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = Path(specification["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"W38 selector {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W38 selector {label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    authorization = protocol.get("authorization", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("model_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
        or authorization.get("development_selection") is not True
        or authorization.get("model_forwards") is not False
        or authorization.get("parameter_updates") is not False
        or authorization.get("formal_evaluation") is not False
    ):
        raise PermissionError("W38 selector crossed its Development-only boundary")


def _zero_policy(policy: dict[str, Any]) -> bool:
    return (
        int(policy.get("optimizer_steps", -1)) == 0
        and int(policy.get("parameter_updates", -1)) == 0
        and int(policy.get("retained_or_test_forwards", -1)) == 0
        and int(policy.get("formal_test_forwards", -1)) == 0
        and int(policy.get("formal_consumption_markers", 0)) == 0
        and policy.get("formal_evaluation_authorized") is False
    )


def validate_frozen_inputs(
    w38: dict[str, Any], w28: dict[str, Any], expected_rows: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    w38_rows = w38.get("composite_predictions", [])
    w28_rows = w28.get("cross_fitted_composite_predictions", [])
    if (
        w38.get("status") != W38_STATUS
        or w38.get("raw_development_gate_passed") is not False
        or len(w38_rows) != expected_rows
        or not _zero_policy(w38.get("policy_audit", {}))
        or w28.get("status") != W28_STATUS
        or w28.get("paper_gate_passed") is not True
        or len(w28_rows) != expected_rows
        or not _zero_policy(w28.get("policy_audit", {}))
    ):
        raise ValueError("W38/W28 inputs are not complete frozen Development results")
    if len({row.get("sample_id") for row in w38_rows}) != expected_rows:
        raise ValueError("W38 Development rows contain duplicate sample IDs")
    if len({row.get("sample_id") for row in w28_rows}) != expected_rows:
        raise ValueError("W28 Development rows contain duplicate sample IDs")
    return w38_rows, w28_rows


def _same_identity(w38: dict[str, Any], w28: dict[str, Any]) -> bool:
    return all(w38.get(key) == w28.get(key) for key in IDENTITY_KEYS)


def select_rows(
    w38_rows: Sequence[dict[str, Any]], w28_rows: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    if len(w38_rows) != len(w28_rows):
        raise ValueError("W38/W28 Development row counts differ")
    w28_by_id = {str(row["sample_id"]): row for row in w28_rows}
    selected: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    for w38 in w38_rows:
        sample_id = str(w38["sample_id"])
        w28 = w28_by_id.get(sample_id)
        if w28 is None or not _same_identity(w38, w28):
            raise ValueError(f"frozen row identity differs: {sample_id}")
        try:
            w38_loss = float(w38["matched_language_loss"])
            w28_loss = float(w28["matched_language_loss"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"matched losses are invalid: {sample_id}") from exc
        if not math.isfinite(w38_loss) or not math.isfinite(w28_loss):
            raise ValueError(f"matched losses are non-finite: {sample_id}")
        source, source_label = (w28, "w28") if w28_loss <= w38_loss else (w38, "w38")
        mode = str(w38["answer_mode"])
        source_counts[source_label] += 1
        mode_counts[f"{mode}::{source_label}"] += 1
        selected.append(
            {
                **w38,
                "prediction": source["prediction"],
                "selector_source": source_label,
                "selector_rule": "all answer modes: lower matched_language_loss; ties->w28",
            }
        )
    if len(selected) != len(w28_by_id):
        raise ValueError("W38/W28 Development sample ID sets differ")
    return selected, dict(sorted(source_counts.items())), dict(sorted(mode_counts.items()))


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
        "complete_development_count": len(rows) == int(protocol["evaluation"]["sample_count"]),
        "all_predictions_from_frozen_inputs": all(
            row.get("selector_source") in {"w28", "w38"} for row in rows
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
        "label_free_loss_only_selection": True,
        "test_and_update_boundary_preserved": True,
    }


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W38 selector protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("W38 selector protocol does not authorize this selector")
    validate_boundary(protocol)
    expected_output = Path(protocol["execution"]["output"]).resolve()
    if args.output.resolve() != expected_output:
        raise ValueError("W38 selector output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W38 selector result: {args.output}")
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
            raise ValueError(f"W38 selector implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path),
            "sha256": observed_file,
        }
    w38 = json.loads(Path(audit["artifacts"]["w38_evaluation_result"]["path"]).read_text())
    w28 = json.loads(Path(audit["artifacts"]["w28_result"]["path"]).read_text())
    w38_rows, w28_rows = validate_frozen_inputs(
        w38, w28, int(protocol["evaluation"]["sample_count"])
    )
    rows, source_counts, mode_counts = select_rows(w38_rows, w28_rows)
    metrics = {SELECTOR_LABEL: common.grouped_metrics(rows), W28_LABEL: w28["metrics"][W28_LABEL]}
    baseline = metrics[W28_LABEL]
    comparison = common.paired_primary_comparison(
        metrics[SELECTOR_LABEL],
        baseline,
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed"]),
    )
    metric_bundle = {"primary": metrics[SELECTOR_LABEL]["primary"]}
    checks = gate_checks(
        {"primary": metrics[SELECTOR_LABEL]["primary"]},
        baseline,
        protocol,
        rows,
    )
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "development_gate_passed": all(checks.values()),
        "sample_count": len(rows),
        "audit": audit,
        "frozen_input_audit": {
            "w38_raw_gate_passed": w38["raw_development_gate_passed"],
            "w38_raw_result_sha256": audit["artifacts"]["w38_evaluation_result"]["sha256"],
            "w28_result_sha256": audit["artifacts"]["w28_result"]["sha256"],
            "w38_raw_failure_preserved": True,
        },
        "selection": {
            "rule": "all answer modes: lower matched_language_loss; ties->w28",
            "source_counts": source_counts,
            "mode_source_counts": mode_counts,
            "label_free_loss_only_selection": True,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "metrics": metrics,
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
                "primary": metric_bundle["primary"],
                "selection": report["selection"],
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
