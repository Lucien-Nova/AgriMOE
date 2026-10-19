#!/usr/bin/env python3
"""Pair B1 Bridge-MoE against B0 Dense on the frozen 4,867 Development rows."""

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
from scripts.evaluate_qwen25_vl7b_development import (
    EXPECTED_STATUS,
    primary_summary,
    read_jsonl,
    resolve_path,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_result(
    protocol: dict[str, Any], arm: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output_dir = resolve_path(protocol["execution"]["outputs"][arm])
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        raise FileNotFoundError(f"{arm} Development result is missing: {result_path}")
    result = json.loads(result_path.read_text())
    if (
        result.get("status") != "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED"
        or result.get("arm") != arm
        or int(result.get("sample_count", -1)) != 4_867
        or result.get("policy_audit", {}).get("test_forwards") != 0
        or result.get("policy_audit", {}).get("parameter_updates") != 0
    ):
        raise ValueError(f"{arm} result is not a complete Development-only evaluation")
    prediction_spec = result["prediction_artifacts"]["full"]
    prediction_path = Path(prediction_spec["path"]).resolve()
    if sha256_file(prediction_path) != prediction_spec["sha256"]:
        raise ValueError(f"{arm} prediction SHA-256 differs")
    rows = read_jsonl(prediction_path)
    if len(rows) != 4_867:
        raise ValueError(f"{arm} prediction count differs")
    rows.sort(key=lambda row: int(row["position"]))
    return result, rows


def scored_primary(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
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
    candidate: list[dict[str, Any]], baseline: list[dict[str, Any]]
) -> dict[str, Any]:
    candidate_by_id = {row["sample_id"]: row for row in candidate}
    baseline_by_id = {row["sample_id"]: row for row in baseline}
    if candidate_by_id.keys() != baseline_by_id.keys():
        raise ValueError("B0/B1 Development identities differ")
    by_task: dict[str, list[float]] = defaultdict(list)
    by_mode: dict[str, list[float]] = defaultdict(list)
    all_differences = []
    for sample_id, candidate_row in candidate_by_id.items():
        baseline_row = baseline_by_id[sample_id]
        identity = (
            "dataset",
            "task_category",
            "answer_mode",
        )
        if any(candidate_row[key] != baseline_row[key] for key in identity):
            raise ValueError(f"B0/B1 stratum identity differs: {sample_id}")
        difference = float(candidate_row["primary_score"]) - float(
            baseline_row["primary_score"]
        )
        all_differences.append(difference)
        by_task[f"{candidate_row['dataset']}::{candidate_row['task_category']}"] .append(
            difference
        )
        by_mode[str(candidate_row["answer_mode"])].append(difference)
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
    comparison = report["comparison"]
    gates = report["decision_checks"]
    lines = [
        "# Qwen2.5-VL-7B AgriMoE Development 冻结报告",
        "",
        f"- 状态：`{report['status']}`",
        f"- 唯一候选：`{report['selected_candidate'] or '未冻结'}`",
        "- 数据边界：完整 4,867 条 Development；Test forwards = 0。",
        "",
        "## 核心指标",
        "",
        "| 模型 | macro dataset-task | visual ablation drop | peak memory MiB |",
        "|---|---:|---:|---:|",
    ]
    for arm in ("b0_dense_continue", "b1_warm_moe"):
        result = report["arms"][arm]
        lines.append(
            "| {arm} | {primary:.10f} | {drop:.10f} | {memory:.1f} |".format(
                arm=arm,
                primary=result["metrics"]["primary"]["macro_dataset_task"],
                drop=result["visual_dependence"]["macro_dataset_task_drop"],
                memory=result["resources"]["peak_memory_mib"],
            )
        )
    lines.extend(
        [
            "",
            "## B1 相对 B0",
            "",
            f"- macro dataset-task 差值：{comparison['macro_dataset_task_difference']:.10f}",
            "- 95% paired bootstrap CI："
            f"[{comparison['paired_bootstrap']['ci95_lower']:.10f}, "
            f"{comparison['paired_bootstrap']['ci95_upper']:.10f}]",
            f"- 最差 dataset-task 差值：{comparison['minimum_dataset_task_difference']:.10f}",
            "",
            "## 预注册判定",
            "",
        ]
    )
    lines.extend(
        f"- {'✅' if passed else '❌'} `{name}`" for name, passed in gates.items()
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    protocol_path = args.protocol.expanduser().resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("wrong Development protocol")
    expected_output = resolve_path(protocol["execution"]["final_report"])
    if args.output.expanduser().resolve() != expected_output:
        raise ValueError("final report path differs from registration")
    if expected_output.exists():
        raise FileExistsError(f"refusing to overwrite final report: {expected_output}")

    b0_result, b0_rows = checked_result(protocol, "b0_dense_continue")
    b1_result, b1_rows = checked_result(protocol, "b1_warm_moe")
    b0_metrics, b0_scored = scored_primary(b0_rows)
    b1_metrics, b1_scored = scored_primary(b1_rows)
    paired = paired_differences(b1_scored, b0_scored)
    bootstrap = paired_stratified_bootstrap(
        b1_scored,
        b0_scored,
        metric="primary_score",
        repeats=int(protocol["selection_gates"]["bootstrap_repeats"]),
        seed=int(protocol["selection_gates"]["bootstrap_seed"]),
    )
    macro_difference = (
        b1_metrics["primary"]["macro_dataset_task"]
        - b0_metrics["primary"]["macro_dataset_task"]
    )
    b0_seconds = float(b0_result["resources"]["elapsed_seconds"])
    b1_seconds = float(b1_result["resources"]["elapsed_seconds"])
    b0_memory = float(b0_result["resources"]["peak_memory_mib"])
    b1_memory = float(b1_result["resources"]["peak_memory_mib"])
    gates = protocol["selection_gates"]
    checks = {
        "both_complete_and_audited": all(b0_result["checks"].values())
        and all(b1_result["checks"].values()),
        "b1_primary_not_below_b0": macro_difference
        >= float(gates["minimum_macro_dataset_task_difference"]),
        "b1_bootstrap_noninferior": float(bootstrap["ci95_lower"])
        >= float(gates["minimum_bootstrap_ci95_lower"]),
        "b1_no_severe_task_regression": paired["minimum_dataset_task_difference"]
        >= float(gates["minimum_dataset_task_difference"]),
        "b1_route_load_noncollapsed": min(b1_result["routing"]["top_fractions"])
        >= float(gates["minimum_top_expert_fraction"]),
        "b1_task_route_specialized": b1_result["routing"][
            "task_expert_mutual_information"
        ]
        >= float(gates["minimum_task_expert_mutual_information"]),
        "b1_memory_overhead_acceptable": b1_memory / max(b0_memory, 1e-9)
        <= float(gates["maximum_peak_memory_ratio"]),
        "b1_runtime_overhead_acceptable": b1_seconds / max(b0_seconds, 1e-9)
        <= float(gates["maximum_elapsed_time_ratio"]),
    }
    selected = "b1_warm_moe" if all(checks.values()) else None
    status = (
        "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_CANDIDATE_FROZEN"
        if selected
        else "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_NO_SPARSE_CANDIDATE"
    )
    report = {
        "format_version": 1,
        "status": status,
        "scope": "B1 sparse Bridge-MoE paired against equal-exposure B0 Dense on Development",
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "sample_count": 4_867,
        "selected_candidate": selected,
        "arms": {
            "b0_dense_continue": {
                "metrics": b0_metrics,
                "routing": b0_result["routing"],
                "visual_dependence": b0_result["visual_dependence"],
                "stability": b0_result["stability"],
                "resources": b0_result["resources"],
                "checkpoint": b0_result["audit"]["checkpoint"],
                "result_sha256": sha256_file(
                    resolve_path(protocol["execution"]["outputs"]["b0_dense_continue"])
                    / "result.json"
                ),
            },
            "b1_warm_moe": {
                "metrics": b1_metrics,
                "routing": b1_result["routing"],
                "visual_dependence": b1_result["visual_dependence"],
                "stability": b1_result["stability"],
                "resources": b1_result["resources"],
                "checkpoint": b1_result["audit"]["checkpoint"],
                "result_sha256": sha256_file(
                    resolve_path(protocol["execution"]["outputs"]["b1_warm_moe"])
                    / "result.json"
                ),
            },
        },
        "comparison": {
            "macro_dataset_task_difference": macro_difference,
            "paired_bootstrap": bootstrap,
            **paired,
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
                "status": status,
                "selected_candidate": selected,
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
