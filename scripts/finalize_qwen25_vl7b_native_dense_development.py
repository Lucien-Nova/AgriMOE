#!/usr/bin/env python3
"""Finalize the equal-exposure native-VLM versus Dense-Bridge Development diagnostic."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import (
    paired_stratified_bootstrap,
    score_prediction_rows,
)
from scripts.evaluate_qwen25_vl7b_development import primary_summary, read_jsonl, resolve_path
from scripts.prepare_qwen25_vl7b_native_dense_development_protocol import (
    ARMS,
)
from scripts.prepare_qwen25_vl7b_native_dense_development_protocol import (
    STATUS as EXPECTED_STATUS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_result(
    protocol: dict[str, Any], protocol_sha256: str, arm: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output_dir = resolve_path(protocol["execution"]["outputs"][arm])
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"{arm} Development result is missing: {result_path}")
    result = json.loads(result_path.read_text())
    policy = result.get("policy_audit", {})
    if (
        result.get("status")
        != "QWEN25_VL7B_NATIVE_DENSE_DEVELOPMENT_ARM_COMPLETED"
        or result.get("arm") != arm
        or int(result.get("sample_count", -1)) != 4_867
        or result.get("audit", {}).get("protocol", {}).get("sha256")
        != protocol_sha256
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("test_forwards", -1)) != 0
        or policy.get("test_for_model_selection") is not False
    ):
        raise ValueError(f"{arm} is not a complete Development-only result")
    prediction_spec = result["prediction_artifacts"]["full"]
    prediction_path = Path(prediction_spec["path"]).resolve()
    if sha256_file(prediction_path) != prediction_spec["sha256"]:
        raise ValueError(f"{arm} prediction SHA-256 differs")
    rows = read_jsonl(prediction_path)
    if len(rows) != 4_867:
        raise ValueError(f"{arm} prediction count differs")
    rows.sort(key=lambda row: int(row["position"]))
    return result, rows


def scored_primary(
    rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metrics = score_prediction_rows(rows)
    per_sample = metrics.pop("per_sample")
    for row in per_sample:
        row["primary_score"] = float(
            row["token_f1"]
            if row["answer_mode"] == "generation"
            else row["task_correct"]
        )
    return {**metrics, "primary": primary_summary(per_sample)}, per_sample


def paired_differences(
    dense: list[dict[str, Any]], native: list[dict[str, Any]]
) -> dict[str, Any]:
    dense_by_id = {str(row["sample_id"]): row for row in dense}
    native_by_id = {str(row["sample_id"]): row for row in native}
    if dense_by_id.keys() != native_by_id.keys():
        raise ValueError("native/Dense Development identities differ")
    by_task: dict[str, list[float]] = defaultdict(list)
    by_mode: dict[str, list[float]] = defaultdict(list)
    all_differences = []
    for sample_id, dense_row in dense_by_id.items():
        native_row = native_by_id[sample_id]
        identity = ("dataset", "task_category", "answer_mode")
        if any(dense_row[key] != native_row[key] for key in identity):
            raise ValueError(f"native/Dense stratum identity differs: {sample_id}")
        difference = float(dense_row["primary_score"]) - float(
            native_row["primary_score"]
        )
        all_differences.append(difference)
        by_task[f"{dense_row['dataset']}::{dense_row['task_category']}"] .append(
            difference
        )
        by_mode[str(dense_row["answer_mode"])].append(difference)
    task = {key: float(np.mean(values)) for key, values in sorted(by_task.items())}
    return {
        "micro_mean_difference": float(np.mean(all_differences)),
        "dataset_task_mean_difference": task,
        "minimum_dataset_task_difference": float(min(task.values())),
        "answer_mode_mean_difference": {
            key: float(np.mean(values)) for key, values in sorted(by_mode.items())
        },
    }


def markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Qwen2.5-VL-7B 原生 VLM 与 Dense Agricultural Bridge 对照",
        "",
        f"- 状态：`{report['status']}`",
        "- 范围：同一 768 次 Train 曝光后，在完整 4,867 条 Development 上离线比较。",
        "- 数据边界：parameter updates = 0；Test forwards = 0。",
        "- 本报告是桥接分支因果诊断，不直接冻结最终 AgriMoE。",
        "",
        "## 核心结果",
        "",
        "| Arm | macro dataset-task | generation F1 | short correct | visual drop |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        result = report["arms"][arm]
        modes = result["metrics"]["primary"]["answer_mode"]
        lines.append(
            "| {arm} | {macro:.10f} | {generation:.10f} | {short:.10f} | {drop:.10f} |".format(
                arm=arm,
                macro=result["metrics"]["primary"]["macro_dataset_task"],
                generation=modes.get("generation", float("nan")),
                short=modes.get("short", float("nan")),
                drop=result["visual_dependence"]["macro_dataset_task_drop"],
            )
        )
    comparison = report["comparison"]
    lines.extend(
        [
            "",
            "## Dense Bridge − Native VLM",
            "",
            f"- macro dataset-task 差值：{comparison['macro_dataset_task_difference']:.10f}",
            "- 95% 配对 bootstrap CI："
            f"[{comparison['paired_bootstrap']['ci95_lower']:.10f}, "
            f"{comparison['paired_bootstrap']['ci95_upper']:.10f}]",
            f"- 最差 dataset-task 差值：{comparison['minimum_dataset_task_difference']:.10f}",
            "",
            "## 预注册判定",
            "",
        ]
    )
    lines.extend(
        f"- {'✅' if passed else '❌'} `{name}`"
        for name, passed in report["decision_checks"].items()
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.expanduser().resolve()
    observed_sha256 = sha256_file(protocol_path)
    if observed_sha256 != args.protocol_sha256:
        raise ValueError("native/dense Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("wrong native/dense Development protocol")
    expected_output = resolve_path(protocol["execution"]["final_report"])
    if args.output.expanduser().resolve() != expected_output:
        raise ValueError("final report path differs from registration")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite final report: {expected_output}")

    native_result, native_rows = checked_result(
        protocol, observed_sha256, "a0_native"
    )
    dense_result, dense_rows = checked_result(
        protocol, observed_sha256, "a1_dense_bridge"
    )
    native_metrics, native_scored = scored_primary(native_rows)
    dense_metrics, dense_scored = scored_primary(dense_rows)
    paired = paired_differences(dense_scored, native_scored)
    gates = protocol["comparison_gates"]
    bootstrap = paired_stratified_bootstrap(
        dense_scored,
        native_scored,
        metric="primary_score",
        repeats=int(gates["bootstrap_repeats"]),
        seed=int(gates["bootstrap_seed"]),
    )
    macro_difference = (
        dense_metrics["primary"]["macro_dataset_task"]
        - native_metrics["primary"]["macro_dataset_task"]
    )
    checks = {
        "both_arms_complete_and_audited": all(native_result["checks"].values())
        and all(dense_result["checks"].values()),
        "dense_macro_not_below_native": macro_difference
        >= float(gates["minimum_dense_minus_native_macro_difference"]),
        "dense_bootstrap_noninferior": float(bootstrap["ci95_lower"])
        >= float(gates["minimum_bootstrap_ci95_lower"]),
        "dense_no_severe_task_regression": paired["minimum_dataset_task_difference"]
        >= float(gates["minimum_dataset_task_difference"]),
    }
    supported = all(checks.values())
    report = {
        "format_version": 1,
        "status": (
            "QWEN25_VL7B_DENSE_BRIDGE_DEVELOPMENT_SUPPORTED"
            if supported
            else "QWEN25_VL7B_DENSE_BRIDGE_DEVELOPMENT_NOT_SUPPORTED"
        ),
        "scope": "equal-exposure Dense Agricultural Bridge causal diagnostic",
        "protocol": {"path": str(protocol_path), "sha256": observed_sha256},
        "sample_count": 4_867,
        "dense_branch_supported": supported,
        "arms": {
            "a0_native": {
                "metrics": native_metrics,
                "routing": native_result["routing"],
                "visual_dependence": native_result["visual_dependence"],
                "stability": native_result["stability"],
                "resources": native_result["resources"],
                "checkpoint": native_result["audit"]["checkpoint"],
                "result_sha256": sha256_file(
                    resolve_path(protocol["execution"]["outputs"]["a0_native"])
                    / "result.json"
                ),
            },
            "a1_dense_bridge": {
                "metrics": dense_metrics,
                "routing": dense_result["routing"],
                "visual_dependence": dense_result["visual_dependence"],
                "stability": dense_result["stability"],
                "resources": dense_result["resources"],
                "checkpoint": dense_result["audit"]["checkpoint"],
                "result_sha256": sha256_file(
                    resolve_path(protocol["execution"]["outputs"]["a1_dense_bridge"])
                    / "result.json"
                ),
            },
        },
        "comparison": {
            "macro_dataset_task_difference": macro_difference,
            "paired_bootstrap": bootstrap,
            **paired,
            "peak_memory_ratio_dense_over_native": float(
                dense_result["resources"]["peak_memory_mib"]
                / max(float(native_result["resources"]["peak_memory_mib"]), 1e-9)
            ),
            "elapsed_time_ratio_dense_over_native": float(
                dense_result["resources"]["elapsed_seconds"]
                / max(float(native_result["resources"]["elapsed_seconds"]), 1e-9)
            ),
        },
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }
    expected_output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(expected_output, report)
    markdown_path = expected_output.with_suffix(".md")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "dense_branch_supported": supported,
                "comparison": report["comparison"],
                "decision_checks": checks,
                "report": str(expected_output),
                "markdown": str(markdown_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
