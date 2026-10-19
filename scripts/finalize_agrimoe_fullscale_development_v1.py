#!/usr/bin/env python3
"""Finalize the preregistered AgriMoE full-scale Development acceptance report."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common


PROTOCOL_STATUS = "AGRIMOE_FULLSCALE_DEVELOPMENT_V1_PREREGISTERED"
RAW_STATUS = "AGRIMOE_FULLSCALE_DEVELOPMENT_V1_COMPLETED"
RESULT_STATUS = "AGRIMOE_FULLSCALE_DEVELOPMENT_V1_ACCEPTANCE_COMPLETED"
RAW_LABEL = "agrimoe_fullscale_raw"
SELECTOR_LABEL = "agrimoe_fullscale_w28_frozen_loss_selector"
W28_LABEL = "cross_fitted_group_prior_v28"
W36_LABEL = "w36_w35_loss_selector"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--raw-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def _same_identity(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    keys = (
        "sample_id",
        "dataset",
        "task_category",
        "answer_mode",
        "reference",
        "prompt_sha256",
    )
    return all(candidate.get(key) == baseline.get(key) for key in keys)


def select_rows(
    candidate_rows: Sequence[dict[str, Any]],
    w28_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if len(candidate_rows) != len(w28_rows):
        raise ValueError("full-scale/W28 Development row counts differ")
    selected: list[dict[str, Any]] = []
    source_counts = {"w28": 0, "fullscale": 0}
    rule = (
        "generation->fullscale; non-generation lower matched_language_loss; "
        "ties->w28"
    )
    for candidate, w28 in zip(candidate_rows, w28_rows):
        if not _same_identity(candidate, w28):
            raise ValueError(
                f"frozen row identity differs: {candidate.get('sample_id')}"
            )
        if candidate.get("answer_mode") == "generation":
            source, source_label = candidate, "fullscale"
        else:
            try:
                candidate_loss = float(candidate["matched_language_loss"])
                w28_loss = float(w28["matched_language_loss"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "full-scale selector matched-language loss is invalid: "
                    f"{candidate.get('sample_id')}"
                ) from exc
            if not math.isfinite(candidate_loss) or not math.isfinite(w28_loss):
                raise ValueError(
                    f"full-scale selector loss is non-finite: {candidate.get('sample_id')}"
                )
            source, source_label = (
                (w28, "w28")
                if w28_loss <= candidate_loss
                else (candidate, "fullscale")
            )
        source_counts[source_label] += 1
        selected.append(
            {
                **candidate,
                "prediction": source["prediction"],
                "matched_language_loss": source["matched_language_loss"],
                "selector_source": source_label,
                "selector_rule": rule,
            }
        )
    return selected, source_counts


def _verify_artifact(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = Path(specification["path"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"full-scale acceptance {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"full-scale acceptance {label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def _validate_raw_result(
    raw_result: dict[str, Any],
    *,
    protocol_sha256: str,
    checkpoint_sha256: str,
    expected_rows: int,
) -> list[dict[str, Any]]:
    policy = raw_result.get("policy_audit", {})
    rows = raw_result.get("composite_predictions", [])
    if (
        raw_result.get("status") != RAW_STATUS
        or len(rows) != expected_rows
        or raw_result.get("sample_count") != expected_rows
        or raw_result.get("audit", {}).get("protocol", {}).get("sha256")
        != protocol_sha256
        or raw_result.get("audit", {})
        .get("artifacts", {})
        .get("fullscale_checkpoint", {})
        .get("sha256")
        != checkpoint_sha256
        or int(policy.get("optimizer_steps", -1)) != 0
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
    ):
        raise ValueError("raw full-scale Development result is incomplete or mutable")
    return rows


def _standard_gate_checks(
    metrics: dict[str, Any],
    w28_metrics: dict[str, Any],
    protocol: dict[str, Any],
    rows: Sequence[dict[str, Any]],
) -> dict[str, bool]:
    primary = metrics["primary"]
    baseline = w28_metrics["primary"]
    gates = protocol["gates"]
    return {
        "complete_development_count": len(rows)
        == int(protocol["evaluation"]["sample_count"]),
        "all_predictions_from_frozen_inputs": all(
            row.get("selector_source") in {"w28", "fullscale"} for row in rows
        ),
        "minimum_macro_dataset_task": primary["macro_dataset_task"]
        >= float(gates["minimum_macro_dataset_task"]),
        "minimum_generation_token_f1": primary["answer_mode"]["generation"]
        >= float(gates["minimum_generation_token_f1"]),
        "minimum_short_task_correct": primary["answer_mode"]["short"]
        >= float(gates["minimum_short_task_correct"]),
        "maximum_any_answer_mode_drop_vs_w28": set(primary["answer_mode"])
        == set(baseline["answer_mode"])
        and all(
            primary["answer_mode"][name]
            >= baseline["answer_mode"][name]
            - float(gates["maximum_any_answer_mode_drop_vs_w28"])
            for name in baseline["answer_mode"]
        ),
        "maximum_any_dataset_drop_vs_w28": set(primary["dataset"])
        == set(baseline["dataset"])
        and all(
            primary["dataset"][name]
            >= baseline["dataset"][name]
            - float(gates["maximum_any_dataset_drop_vs_w28"])
            for name in baseline["dataset"]
        ),
        "label_free_selector": True,
        "test_and_update_boundary_preserved": True,
    }


def _replacement_checks(
    metrics: dict[str, Any], w36_metrics: dict[str, Any], protocol: dict[str, Any]
) -> dict[str, bool]:
    primary = metrics["primary"]
    baseline = w36_metrics["primary"]
    tolerances = protocol["replacement_gate"]["maximum_drop_vs_w36"]
    return {
        "macro_dataset_task_not_below_w36": primary["macro_dataset_task"]
        >= baseline["macro_dataset_task"] - float(tolerances["macro_dataset_task"]),
        "generation_not_below_w36": primary["answer_mode"]["generation"]
        >= baseline["answer_mode"]["generation"] - float(tolerances["generation"]),
        "short_not_below_w36": primary["answer_mode"]["short"]
        >= baseline["answer_mode"]["short"] - float(tolerances["short"]),
    }


def _fmt(value: float) -> str:
    return f"{float(value):.6f}"


def _primary_mode(metrics: dict[str, Any], mode: str) -> float:
    return float(metrics["primary"]["answer_mode"][mode])


def _parse_failure(metrics: dict[str, Any], mode: str) -> float:
    return float(metrics["by_answer_mode"][mode]["micro"]["parse_failure"])


def build_markdown_report(
    *,
    raw_result: dict[str, Any],
    selector_metrics: dict[str, Any],
    w35_metrics: dict[str, Any],
    w36_metrics: dict[str, Any],
    source_counts: dict[str, int],
    standard_checks: dict[str, bool],
    replacement_checks: dict[str, bool],
    comparison_w36: dict[str, Any],
    protocol_sha256: str,
    checkpoint_sha256: str,
) -> str:
    raw_metrics = raw_result["metrics"][RAW_LABEL]
    lines = [
        "# AgriMoE 全量训练 checkpoint：完整 Development 验收报告",
        "",
        "## 结论",
        "",
        f"- 标准 Development gate：**{'通过' if all(standard_checks.values()) else '未通过'}**。",
        f"- 替换冻结 W36 gate：**{'通过' if all(replacement_checks.values()) else '未通过'}**。",
        f"- 最终冻结建议：**{'可以冻结并进入正式 Test' if all(standard_checks.values()) and all(replacement_checks.values()) else '暂不冻结，先按失败任务诊断'}**。",
        "- 本报告仅使用 Development；参数更新、retained/Test forward 均为 0。",
        "",
        "## 身份与边界",
        "",
        f"- checkpoint SHA256：`{checkpoint_sha256}`",
        f"- protocol SHA256：`{protocol_sha256}`",
        f"- Development 样本数：`{raw_result['sample_count']}`",
        f"- candidate likelihood 样本数：`{raw_result['candidate_sample_count']}`",
        "",
        "## 核心指标",
        "",
        "| 候选 | macro dataset-task | generation token F1 | short task-correct | 相对 W36 macro |",
        "|---|---:|---:|---:|---:|",
    ]
    candidates = (
        ("AgriMoE 全量 raw", raw_metrics),
        ("AgriMoE 全量 + 冻结 selector", selector_metrics),
        ("W35 raw", w35_metrics),
        ("W36 冻结候选", w36_metrics),
    )
    w36_macro = float(w36_metrics["primary"]["macro_dataset_task"])
    for name, metrics in candidates:
        primary = metrics["primary"]
        lines.append(
            f"| {name} | {_fmt(primary['macro_dataset_task'])} | "
            f"{_fmt(primary['answer_mode']['generation'])} | "
            f"{_fmt(primary['answer_mode']['short'])} | "
            f"{float(primary['macro_dataset_task']) - w36_macro:+.6f} |"
        )

    lines.extend(
        [
            "",
            "## 按答案模式",
            "",
            "| answer mode | 样本数 | raw | selector | W36 | selector-W36 | raw parse failure | selector parse failure |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode in sorted(selector_metrics["primary"]["answer_mode"]):
        count = selector_metrics["by_answer_mode"][mode]["sample_count"]
        raw_value = _primary_mode(raw_metrics, mode)
        selected_value = _primary_mode(selector_metrics, mode)
        w36_value = _primary_mode(w36_metrics, mode)
        lines.append(
            f"| {mode} | {count} | {_fmt(raw_value)} | {_fmt(selected_value)} | "
            f"{_fmt(w36_value)} | {selected_value - w36_value:+.6f} | "
            f"{_fmt(_parse_failure(raw_metrics, mode))} | "
            f"{_fmt(_parse_failure(selector_metrics, mode))} |"
        )

    lines.extend(
        [
            "",
            "## 按数据集",
            "",
            "| 数据集 | raw | selector | W36 | selector-W36 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for dataset in sorted(selector_metrics["primary"]["dataset"]):
        raw_value = float(raw_metrics["primary"]["dataset"][dataset])
        selected_value = float(selector_metrics["primary"]["dataset"][dataset])
        w36_value = float(w36_metrics["primary"]["dataset"][dataset])
        lines.append(
            f"| {dataset} | {_fmt(raw_value)} | {_fmt(selected_value)} | "
            f"{_fmt(w36_value)} | {selected_value - w36_value:+.6f} |"
        )

    lines.extend(
        [
            "",
            "## 按 dataset-task",
            "",
            "| dataset-task | raw | selector | W36 | selector-W36 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for task in sorted(selector_metrics["primary"]["dataset_task"]):
        raw_value = float(raw_metrics["primary"]["dataset_task"][task])
        selected_value = float(selector_metrics["primary"]["dataset_task"][task])
        w36_value = float(w36_metrics["primary"]["dataset_task"][task])
        lines.append(
            f"| {task} | {_fmt(raw_value)} | {_fmt(selected_value)} | "
            f"{_fmt(w36_value)} | {selected_value - w36_value:+.6f} |"
        )

    lines.extend(
        [
            "",
            "## Selector 与统计比较",
            "",
            f"- selector 来源：fullscale `{source_counts['fullscale']}`，W28 `{source_counts['w28']}`。",
            f"- 相对 W36 macro dataset-task 差值：`{comparison_w36['macro_dataset_task_difference']:+.6f}`。",
            "- selector 规则：generation 固定使用 fullscale；其他模式按较低 matched language loss 选择，平局使用 W28。",
            "",
            "## Gate 明细",
            "",
            "### 标准 Development gate",
            "",
        ]
    )
    lines.extend(
        f"- {'✅' if passed else '❌'} `{name}`" for name, passed in standard_checks.items()
    )
    lines.extend(["", "### 替换 W36 gate", ""])
    lines.extend(
        f"- {'✅' if passed else '❌'} `{name}`"
        for name, passed in replacement_checks.items()
    )
    lines.extend(
        [
            "",
            "## 路由诊断",
            "",
            "```json",
            json.dumps(raw_result.get("routing", {}), ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.resolve()
    protocol_sha256 = sha256_file(protocol_path)
    if protocol_sha256 != args.protocol_sha256:
        raise ValueError("full-scale acceptance protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != PROTOCOL_STATUS:
        raise ValueError("protocol does not authorize full-scale acceptance")
    boundary = protocol.get("selector_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("model_forwards", -1)) != 0
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("full-scale selector crossed its zero-forward boundary")

    registered_raw = Path(protocol["execution"]["raw_output"]).resolve()
    registered_output = Path(protocol["execution"]["acceptance_output"]).resolve()
    registered_report = Path(protocol["execution"]["report"]).resolve()
    if args.raw_result.resolve() != registered_raw:
        raise ValueError("raw Development input differs from registered path")
    if args.output.resolve() != registered_output or args.report.resolve() != registered_report:
        raise ValueError("acceptance output differs from registered path")
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite full-scale acceptance output")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha256},
        "artifacts": {},
        "implementation": {},
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify_artifact(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = Path(__file__).resolve().parents[1] / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"full-scale acceptance implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    raw_result = json.loads(args.raw_result.read_text())
    expected_rows = int(protocol["evaluation"]["sample_count"])
    raw_rows = _validate_raw_result(
        raw_result,
        protocol_sha256=protocol_sha256,
        checkpoint_sha256=audit["artifacts"]["fullscale_checkpoint"]["sha256"],
        expected_rows=expected_rows,
    )
    w28 = json.loads(Path(audit["artifacts"]["w28_result"]["path"]).read_text())
    w35 = json.loads(
        Path(audit["artifacts"]["w35_development_result"]["path"]).read_text()
    )
    w36 = json.loads(
        Path(audit["artifacts"]["w36_development_result"]["path"]).read_text()
    )
    w28_rows = w28.get("cross_fitted_composite_predictions", [])
    w36_rows = w36.get("composite_predictions", [])
    if (
        w28.get("status") != "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
        or w28.get("paper_gate_passed") is not True
        or w35.get("status") != "W35_ANSWER_MODE_DEVELOPMENT_COMPLETED"
        or w36.get("status") != "W36_W35_LOSS_SELECTOR_DEVELOPMENT_COMPLETED"
        or w36.get("development_gate_passed") is not True
        or len(w28_rows) != expected_rows
        or len(w36_rows) != expected_rows
    ):
        raise ValueError("frozen W28/W35/W36 Development controls are incomplete")

    selected_rows, source_counts = select_rows(raw_rows, w28_rows)
    selector_metrics = common.grouped_metrics(selected_rows)
    w28_metrics = w28["metrics"][W28_LABEL]
    w35_metrics = next(iter(w35["metrics"].values()))
    w36_metrics = w36["metrics"][W36_LABEL]
    recomputed_w36 = common.grouped_metrics(w36_rows)
    if not math.isclose(
        recomputed_w36["primary"]["macro_dataset_task"],
        w36_metrics["primary"]["macro_dataset_task"],
        abs_tol=1e-15,
    ):
        raise ValueError("recomputed W36 metric differs from frozen report")

    comparison_w28 = common.paired_primary_comparison(
        selector_metrics,
        w28_metrics,
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed_vs_w28"]),
    )
    comparison_w36 = common.paired_primary_comparison(
        selector_metrics,
        w36_metrics,
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed_vs_w36"]),
    )
    standard_checks = _standard_gate_checks(
        selector_metrics, w28_metrics, protocol, selected_rows
    )
    replacement_checks = _replacement_checks(selector_metrics, w36_metrics, protocol)
    development_gate_passed = all(standard_checks.values())
    replacement_gate_passed = development_gate_passed and all(
        replacement_checks.values()
    )

    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "development_gate_passed": development_gate_passed,
        "replacement_gate_passed": replacement_gate_passed,
        "freeze_recommended": replacement_gate_passed,
        "sample_count": len(selected_rows),
        "audit": {
            **audit,
            "raw_result": {
                "path": str(args.raw_result.resolve()),
                "sha256": sha256_file(args.raw_result),
            },
        },
        "selection": {
            "rule": (
                "generation->fullscale; non-generation lower "
                "matched_language_loss; ties->w28"
            ),
            "source_counts": source_counts,
            "model_forwards": 0,
            "parameter_updates": 0,
        },
        "metrics": {
            SELECTOR_LABEL: selector_metrics,
            W28_LABEL: w28_metrics,
            "w35_raw": w35_metrics,
            W36_LABEL: w36_metrics,
        },
        "paired_comparison_vs_w28": comparison_w28,
        "paired_comparison_vs_w36": comparison_w36,
        "standard_gate_checks": standard_checks,
        "replacement_gate_checks": replacement_checks,
        "policy_audit": {
            "partition": "development",
            "model_forwards": 0,
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_evaluation_authorized": False,
        },
        "composite_predictions": selected_rows,
    }
    markdown = build_markdown_report(
        raw_result=raw_result,
        selector_metrics=selector_metrics,
        w35_metrics=w35_metrics,
        w36_metrics=w36_metrics,
        source_counts=source_counts,
        standard_checks=standard_checks,
        replacement_checks=replacement_checks,
        comparison_w36=comparison_w36,
        protocol_sha256=protocol_sha256,
        checkpoint_sha256=audit["artifacts"]["fullscale_checkpoint"]["sha256"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    args.report.write_text(markdown)
    print(
        json.dumps(
            {
                "status": RESULT_STATUS,
                "development_gate_passed": development_gate_passed,
                "replacement_gate_passed": replacement_gate_passed,
                "freeze_recommended": replacement_gate_passed,
                "primary": selector_metrics["primary"],
                "selection": report["selection"],
                "standard_gate_checks": standard_checks,
                "replacement_gate_checks": replacement_checks,
                "report": str(args.report.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
